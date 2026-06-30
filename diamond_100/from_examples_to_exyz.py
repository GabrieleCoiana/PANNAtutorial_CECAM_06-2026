# -*- coding: utf-8 -*-
"""
Created on Thu Apr 11 11:31:47 2024

@author: Gabriele Coiana
"""
import os, shutil
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from panna.lib import ExampleJsonWrapper
from ase import Atoms
from ase.io import write
from ase.visualize import view

## FUNCTIONS ### 

def collect_from_json(filedict):
    '''
    Returns:
    --------    
    spec_label: array of element labels per atom; new in y2ace  
    config_energy: array of total energy of configuration and units
    lattvecs: lattice vectors
    positions: position vectors of each atom
    forces: force vectors of each atom
    
    Parameters:
    -----------
    filedict: dictionary loaded from .example file

    '''
    length_units = filedict['unit_of_length']
    config_energy = filedict['energy']
    lattvecs = np.array(filedict['lattice_vectors'])
    species_data = filedict['atoms']
    spec_label = [sval[1] for sval in species_data] # species label list
    pos_forces = [] # parsing position, and forces  
    # charges = []
    for i,sval in enumerate(species_data):
        pos_forces.append(sval[2:4])
        # charges.append(sval[4])
    
    pos_forces = np.array(pos_forces) # pos_forces[atom][pos,force][x,y,z]
    positions,forces = pos_forces[:,0],pos_forces[:,1]
    # charges = np.array(charges)

    return spec_label,config_energy,length_units,lattvecs,positions,forces#, charges

energies = []
Ry_to_ev = 13.605703976
folder = 'datasets/training_set/'
files = os.listdir(folder)[0:]
nats = []
atoms_list = []
# folderout = 'datasets/training_set/'

for i, file in enumerate(files):
    with open(folder+file, 'r') as f:  
        example = json.load(f)

    spec_label,config_energy,length_units,lattvecs,positions,forces = collect_from_json(example)
    energy = config_energy[0] * Ry_to_ev
    if energy < -6000: # then it's probably graphite
        continue
    
    # shutil.copyfile(folder+file, folderout+file)
    nat = len(spec_label)
    energies.append(energy)#/nat)
    nats.append(nat)
    
    atoms = Atoms(
        symbols=spec_label,
        positions=positions,
        cell=lattvecs,
        pbc=True,
    )
    print('a,b,c', np.linalg.norm(lattvecs, axis=1))
    print(atoms.cell.angles())
    print(len(atoms))
    print()

    atoms.info["energy"] = energy
    atoms.info["length_units"] = length_units

    if forces is not None:
        atoms.arrays["forces"] = forces

    atoms_list.append(atoms)
    
    view(atoms)
    if i == 10:
        break

# write("train_set.extxyz", atoms_list, format="extxyz")


# species_list = []
# all_examples = []
# for file in os.listdir(folder):
#     if os.path.splitext(file)[-1] == '.example':
#         all_examples.append(file)
# example = ExampleJsonWrapper(os.path.join(folder,all_examples[0]),species_list)
  


# =============================================================================
# energy
av_energy = np.average(energies)
print(av_energy)
fig,ax = plt.subplots()
ax.scatter(np.arange(len(energies)), energies)
ax.axhline(av_energy)
# =============================================================================

# # =============================================================================
# # n atoms
# fig,ax = plt.subplots(dpi=300)
# ax.scatter(np.arange(len(nats)), nats)
# # =============================================================================

# # =============================================================================
# # positions
# from ase import Atoms
# from ase.visualize import view
# atoms = Atoms('C16', positions)
# view(atoms)
# # fig = plt.figure(dpi=300)
# # ax = fig.add_subplot(projection='3d')
# # for i in range(16):
# #     ax.scatter(*positions[i])
# # =============================================================================



