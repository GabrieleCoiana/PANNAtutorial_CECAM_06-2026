# -*- coding: utf-8 -*-
"""
Created on Wed Jun 26 15:58:40 2024

@author: Gabriele Coiana
"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
from ase.io.extxyz import read_extxyz

f = open('train_set.xyz', 'r')
ds = read_extxyz(f, index=slice(0,99999,1))

folder = 'datasets/training_set'
# os.mkdir(folder)
energies, forceslist = [], []
list_num_atoms = []
avg_energy = -278858
for i, atoms in enumerate(ds): 
    print(i)
    
    name = ''#atoms.info['name']#.replace("'", "")
    category = 'diamond'#atoms.info['category'].replace("/","-")
    units = 'angstrom'
    at_pos_units = 'cartesian'
    forces = atoms.get_forces().tolist()#atoms.arrays['REF_forces'].tolist()
    latvec = np.array(atoms.cell).tolist()
    energy = atoms.get_potential_energy() #- avg_energy*len(forces)#atoms.info['REF_energy']
    # fe = atoms.info['free_energy']

    dic = {}
    lista = []
    for ((j, atom), force) in zip( enumerate(atoms), forces):
        index = j+1
        species = atom.symbol
        position = atom.position.tolist()

        lista.append([index, species, position, force])
        
    dic['atoms'] = lista
    dic['unit_of_length'] = units
    dic['lattice_vectors'] = latvec
    dic['atomic_position_unit'] = at_pos_units
    dic['energy'] = [energy, 'ev']
    
    os.mkdirs(folder)
    with open(folder+category+'_'+name+'_'+str(i)+'.example', 'w') as f:
        json.dump(dic, f)
    
    list_num_atoms.append(len(forces))
    energies.append(energy / len(forces))
    forceslist = np.concatenate((forceslist, np.ravel(forces)))


print('avg energy ', np.average(energies))        
print('list num atoms', list_num_atoms)
f.close()


fig,ax = plt.subplots(dpi=300)
ax.hist(np.array(forceslist), bins=100)