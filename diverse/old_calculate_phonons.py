# -*- coding: utf-8 -*-
"""
Created on Tue Jul 30 10:48:20 2024

@author: Gabriele Coiana
"""
import numpy as np
from old_phonon_utils import *
import sys

print('\n\n\nHello, lets start!\n')
print('Getting input parameters...')

# =============================================================================
# Parameters
file_initial_conf = 'POSCARS/POSCAR_graphite'
file_initial_conf_lmp_relax = 'POSCAR_graphite.lmp'
file_fc = 'FORCE_SETS'
appendix=''
N1, N2, N3 = 1,1,1
disp = 0.001
kinput_scaled = kinput_scaled = np.array([
    [0.000, 0.000, 0.000],   # Γ
    [0.333, 0.333, 0.000],   # K
    [0.000, 0.500, 0.000],   # M
    [0.000, 0.000, 0.000],   # Γ
    [0.000, 0.000, 0.500]    # A
])#np.fromstring(sys.argv[6], sep=',').reshape((-1,3))##np.array([[0,0,0], [0.5,0,0.5], [0.5, 0.2, 0.7], [0.5,0.5,0.5], [0,0,0]]) #np.array([[0,0,0],[1/3,1/3,0],[0.5,0,0],[0,0,0]])#
labels= ['$\Gamma$','K','M','$\Gamma$', 'A'] #
interp = 10
# =============================================================================

# =============================================================================
# Merely supercell and BZ path creation
Nqs_path, ks_path, ks_path_scaled, kk, x_labels, Hk = get_commensurate_kpath(file_initial_conf, 1,1,1,N1, N2, N3, kinput_scaled, labels)
natuc, n_atom_unit_cell, Masses, huc, Suc, Ruc, SCell, S0, R0, R0_repeat, masses, masses_uc = read_POSCAR_and_masses(file_initial_conf,  N1, N2, N3)
SCell_lmp_norelax, huc_lmp_relax, Suc_lmp_relax, Ruc_lmp_relax, SCell_lmp_relax, S0_lmp_relax, R0_lmp_relax, R0_repeat_lmp_relax, masses_lmp_relax, masses_uc_lmp_relax = read_SPOSCAR_and_masses(file_initial_conf_lmp_relax, n_atom_unit_cell, Masses, N1, N2, N3)
kps_sc, kps, x = get_kpath_many(ks_path_scaled, Hk, npoints=interp+1)
Rot = SCell @ np.linalg.inv(SCell_lmp_relax)
# assert np.allclose(Rot.T, np.linalg.inv(Rot), atol=1e-02)
SCell = Rot @ SCell_lmp_relax
R0 = (Rot @ R0_lmp_relax.T).T

print("Relaxed unit cell is \n", SCell/[N1,N2,N3])
print('Volume of unit cell [A3]:', np.linalg.det(SCell/[N1,N2,N3]))
# =============================================================================


print(' Masses: ', Masses)
print(' Number of atoms per unit cell', n_atom_unit_cell)
print(' Supercell: ', N1, N2, N3)
print(' k path: ', [y.tolist() for y in kinput_scaled])
print()

# =============================================================================
# Calculating phonons
print('Now calculating FORCE_CONSTANTS...')
K = get_K(N1,N2,N3,natuc,disp, file_fc, appendix, saveK=False) 

frequencies_list = np.zeros((natuc*3, len(kps)))
eigvecs_list = np.zeros((len(kps), natuc*3, natuc*3), dtype=complex)
for i in range(len(kps)):
    k = kps[i] #ks_path[i]
    k_scal = kps_sc[i] #ks_path_scaled[i]
    print('\t kpoint scaled: ', i, k_scal)

    
    # harmonic things
    D = get_D(k, K,N1,N2,N3,R0,masses_uc, natuc, SCell)
    eigvals, eigvecs, omegas = get_eigvals_eigvec(D)
    frequencies_list[:,i] = omegas 
    eigvecs_list[i] = eigvecs
# =============================================================================


# # =============================================================================
# # saving to file frequencies and eigenvectors
# save_freqs_and_eigvecs(x,kk,x_labels, frequencies_list, eigvecs_list, appendix)
# # =============================================================================




