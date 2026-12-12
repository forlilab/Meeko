from collections import namedtuple
import logging
from rdkit import Chem
from rdkit.Chem import AllChem, rdGeometry, rdChemReactions
import warnings
from .utils.geomutils import kabsch
from .polymer import find_graph_paths

logger = logging.getLogger(__name__)

from collections import defaultdict
def nested_dict():
    return defaultdict(nested_dict)


CovLigandPrepared = namedtuple("CovalentLigandPrepared", ["mol", "res_id", "at_names", "smarts", "smarts_indices", "indices", "label"])


class CovalentBuilder(object):
    """ Class to perform structural alignments of ligands containing the target side chain attached
        to run tethered covalent dockings

        The class is instantiated for a given target, with a list of one or more residues, then
        ligands can be processed sequentially ( CovalentBuilder.process() )

            receptor_mol    :       ProDy molecule
            residue_string  :       string specifying residues to process. Examples:
                                    ":LYS:"              (all LYS, default atom names: CA,CB)
                                    "A:LYS:204:CA,CB"
                                    "A:HIS::ND1,CE1"     (all HIS on chain A)

    """
    def __init__(self, receptor_mol, residue_string):
        self.rec = receptor_mol
        selection_tuple = self.parse_residue_string(residue_string, force_CA_CB=True)
        # selection tuple: (chain, res, num, atname1, atname2)
        # only 'res' and 'atname[1|2]' are required, the rest is optional,
        # e.g: (None, res, None, 'CA', 'CB')
        out = self._generate_prody_selection(selection_tuple)
        self._compact_selection(out)

    def _generate_prody_selection(self, residue):
        """ find the atoms of the requested residue(s) in the receptor,
            returns a boolean mask over the receptor atoms """
        chid, res_type, res_num, atname1, atname2 = residue
        names = self.rec.getNames()
        found = (self.rec.getResnames() == res_type) & ((names == atname1) | (names == atname2))
        if not chid == "":
            found &= self.rec.getChids() == chid
        if not res_num == "":
            found &= self.rec.getResnums() == int(res_num)
        logger.info("CovalentBuilder> searching for residue: chain[%s] residue[%s] number[%s] atom names [%s,%s]" % (
            chid, res_type, res_num, atname1, atname2))
        if not found.any():
            logger.error("ERROR: no residue found with the following specification: chain[%s] residue[%s] number[%s] atom names [%s,%s]"% (
                chid, res_type, res_num, atname1, atname2))
            raise ValueError
        return (found, atname1, atname2)
        # returnsout

    def _compact_selection(self, sel_info, allow_missing=False):
        """ process the selected receptor atoms and return a dictionary with the structure { res_id : (at1_coord, at2_coord), ...} """
        self.residues = {}
        # for (sel, at1, at2) in sel_info:
        sel, at1, at2 = sel_info
        pairs = (at1, at2)
        chains = self.rec.getChids()[sel]
        res = self.rec.getResnames()[sel]
        num = self.rec.getResnums()[sel]
        names = self.rec.getNames()[sel]
        coords = self.rec.getCoords()[sel]
        for i in range(len(chains)):
            res_id = (chains[i], res[i], num[i])
            if not res_id in self.residues:
                self.residues[res_id] = [None, None]
            # preserve the order of the coordinates
            # as specified by the atom names order
            idx = pairs.index(names[i])
            self.residues[res_id][idx] = {'coords':coords[i], 'atname':names[i]}
        res_id_list = list(self.residues.keys())
        for res_id in res_id_list:
            if None in self.residues[res_id]:
                c,r,n = res_id
                f = [ x['atname'] if not x is None else "None" for x in  self.residues[res_id]]
                warnings.warn("One or more atoms are missing in residue %s:%s%d (requested: %s,%s | found: %s,%s)" % (c,r,n,at1,at2, f[0], f[1]), RuntimeWarning)
                if not allow_missing:
                    raise ValueError
                del self.residues[res_id]
        # from pprint import pprint as pp
        # pp(self.residues)

    def process(self, ligand, smarts=None, smarts_indices=None, indices=None, first_only=False):
        """ process the ligand for the residue(s) specified for the current receptor"""
        if (smarts is None) and (indices is None):
            raise ValueError("Specify at least one criterion, either SMARTS pattern or atom indices (2)")
        # if SMARTS are specified, use that to define (or override) indices
        if not smarts is None:
            indices = self.find_smarts(ligand, smarts, smarts_indices, first_only)
        if len(indices) == 0:
            warnings.warn("SMARTS pattern didn't match any atoms", RuntimeWarning)
        #print("CovalentBuilder> Generating %d ouput alignments (%d residues)" % (len(indices)*len(self.residues), len(self.residues) ))
        # perform alignments
        for i, idx_pair in enumerate(indices):
            for res_info, res_coord in self.residues.items():
                if len(indices)>1:
                    counter = "_%d" % (i+1)
                else:
                    counter = ""
                chain, res, num, = res_info
                at_names = [ x['atname'] for x in res_coord ]
                coord = [ x['coords'] for x in res_coord ]
                label = "%s:%s%s%s" % (chain, res, num, counter)
                mol = self.transform(ligand, idx_pair, coord)
                yield CovLigandPrepared(mol, res_info, at_names, smarts, smarts_indices, idx_pair,label)

    def find_smarts(self, mol, smarts, smarts_indices, first_only):
        """ find occurrences of the SMARTS indices atoms in the requested SMARTS"""
        indices = []
        patt = Chem.MolFromSmarts(smarts)
        smarts_size = patt.GetNumAtoms()
        if smarts_indices[0] >= smarts_size or smarts_indices[1] >= smarts_size:
            raise ValueError("SMARTS index exceeds number of atoms in SMARTS (%d)" % (smarts_size))
        found = mol.GetSubstructMatches(patt)
        #print("CovalentBuilder> ligand patterns found: ", found, "[ use only first: %s ]" % first_only)
        if len(found)>1 and first_only:
            warnings.warn("The specified ligand pattern returned more than one match: [%d] (potential ambiguity?)" % len(found), RuntimeWarning)
        for f in found:
            #print("CovalentBuilder> processing:", f, "with ", smarts_indices)
            indices.append([f[x] for x in smarts_indices])
            #print("CovalentBuilder> ligand indices stored:", indices)
            if first_only:
                return indices
        return indices

    def transform(self, ligand, index_pair, coord):
        """ generate translatead and aligned molecules for each of the indices requested
            and for all the residues defined in the class constructor

            SOURCE: https://sourceforge.net/p/rdkit/mailman/message/36750909/
        """
        # make a copy of the ligand
        # TODO: maybe define new conformers?
        mol = Chem.Mol(ligand)
        target = Chem.MolFromSmiles("CC")
        # add hydrogens
        target = Chem.AddHs(target)
        # generate 3D coords
        AllChem.EmbedMolecule(target)
        # get the first conformer
        conf = target.GetConformer()
        # set coordinates to the ones of the actual target residue
        c1 = rdGeometry.Point3D( coord[0][0], coord[0][1], coord[0][2] )
        c2 = rdGeometry.Point3D( coord[1][0], coord[1][1], coord[1][2] )
        conf.SetAtomPosition(0, c1)
        conf.SetAtomPosition(1, c2)
        # perform alignment
        Chem.rdMolAlign.AlignMol(mol, target, -1, -1,[(index_pair[0],0), (index_pair[1], 1)] )
        return mol

    @classmethod
    def parse_residue_string(cls, string, force_CA_CB=True):
        chain, res, num, *atom_names = string.split(":")
        #print("PARSED c:%s r:%s n:%s AAA:%s" % (chain, res, num, atom_names))
        if not num == "":
            if not num.isdigit():
                raise ValueError('NUM must be an integer in "CHAIN:RES:NUM" or "CHAIN:RES:NUM:ATOM1,ATOM2"')
        # parse atom names
        #  TODO clean all specifications
        if atom_names == []:
            atom_names = "CA,CB"
        else:
            atom_names = atom_names[0]
        # trigger error if comma not found
        a1, a2 = atom_names.split(",")
        # check that the legacy_format flag is not used
        if force_CA_CB and (not a1 == 'CA' or not a2 == 'CB'):
            msg  = "Atom names expected to be CA,CB but got %s,%s instead.\n" % (a1, a2)
            raise RuntimeError(msg)
        residue = (chain, res, num, a1, a2)
        return residue


def react_and_anchor(anchor_mol, ligand, smarts_rxn, scrub, align_atoms):
    rxn = rdChemReactions.ReactionFromSmarts(smarts_rxn)
    if len(rxn.GetProducts()) != 1:
        raise ValueError(f"reaction {smarts_rxn} must have one product, but has {len(rxn.GetProducts())}")
    if len(rxn.GetReactants()) != 2:
        raise ValueError(f"reaction {smarts_rxn} must have two reactants, but has {len(rxn.GetReactants())}")
    products = rxn.RunReactants([anchor_mol, ligand])
    # todo: enumerate chiral products
    newmols = []
    for product in products:
        mol = product[0]
        to_anchor = {}
        for i, atom in enumerate(mol.GetAtoms()):
            if atom.HasProp("react_idx") and atom.GetIntProp("react_idx") == 0:
                to_anchor[atom.GetIdx()] = atom.GetIntProp("react_atom_idx") 
        to_live = {j: i for i, j in to_anchor.items()}
        scrubbed_mols = scrub(mol)
        for newmol in scrubbed_mols:
            mapping = newmol.GetSubstructMatch(mol)
            anchor_pos = anchor_mol.GetConformer().GetPositions()[align_atoms]
            live_atoms = [mapping[to_live[i]] for i in align_atoms]
            mov_pos = newmol.GetConformer().GetPositions()
            mov_pos_sel = mov_pos[live_atoms]
            R, t = kabsch(mov_pos_sel, anchor_pos)
            new_pos = mov_pos @ R.T + t
            conformer = newmol.GetConformer()
            for i, xyz in enumerate(new_pos):
                xyz = [xyz[0], xyz[1], xyz[2]]
                conformer.SetAtomPosition(i, xyz)
            newmols.append(newmol) 
    return newmols


def get_reacted_monomers(monomer, ligand, smarts_rxn, scrub):
    inv = {j: i for i, j in monomer.molsetup_mapidx.items()}
    link_atoms = [inv[i] for i in monomer.template.link_labels]
    graph = {atom.index: atom.graph for atom in monomer.molsetup.atoms}
    align_atoms = set()
    for i in range(len(link_atoms) - 1):
        start_node = link_atoms[i]
        end_nodes = [k for (j, k) in enumerate(link_atoms) if j != i]
        backbone = find_graph_paths(graph, start_node, end_nodes)
        for path in backbone:
            for index in path:
                align_atoms.add(index)
    align_atoms = list(align_atoms)
    anchor_mol = monomer.molsetup.mol 
    mols = react_and_anchor(anchor_mol, ligand, smarts_rxn, scrub, align_atoms)
    return mols
