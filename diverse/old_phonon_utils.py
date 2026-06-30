# -*- coding: utf-8 -*-
"""
Created on Tue Jul 30 10:46:05 2024

@author: Gabriele Coiana
"""
import numpy as np
import os

def get_K(N1,N2,N3,na, disp, filename, appendix, saveK=False):
    """
    Builds the stiffness matrix
    """
    N = N1*N2*N3*na
    K = np.zeros((na*3,N*3))
    with open(filename,'r') as f:
        A = f.readlines()
    
    i = 0
    for l in range(5,(3+N)*na*3,3+N):
        B = A[l:l+N]
        with open('try','w') as g: 
            g.writelines(B)
        C = np.loadtxt('try')
        D = C.reshape(1,N*3)
        K[i,:] = D
        i = i + 1
    os.remove('try')  
    if saveK:
        np.savetxt('K', K)
    return -K/(disp)#*0.5292) # convert to ev/A 

def read_POSCAR_and_masses(file, N1, N2, N3):
    # Unit cell 
    conv = np.genfromtxt(file, skip_header=1, max_rows=1, usecols=(0))
    A_to_bohr = 1# 1.88973        
    huc = np.genfromtxt(file,skip_header=2, max_rows=3, usecols=(0,1,2)).T * conv * A_to_bohr
    Suc = np.genfromtxt(file, skip_header=8, usecols=(0,1,2))
    
    with open(file, 'r') as f:
        string = f.readlines()[5]
        ind = string.find('=')+1
        Masses = np.fromstring(string[ind:], sep=',')
    n_atom_primitive_cell = np.genfromtxt(file, skip_header=6, max_rows=1, dtype=int),
    n_atom_primitive_cell = np.ravel(n_atom_primitive_cell)
    
    natuc = len(Suc[:,0])
    Ruc = (huc @ Suc.T).T #Suc @ huc
    
    
    # Supercell 
    N1N2N3 = N1*N2*N3
    H = huc * [N1,N2,N3]

    x1 = np.arange(0,N1)/N1
    x2 = np.arange(0,N2)/N2
    x3 = np.arange(0,N3)/N3
    comb = np.array(np.meshgrid(x1,x2,x3)).T.reshape(-1,3)
    comb2 = np.copy(comb)
    comb2[:,0] = comb[:,1]
    comb2[:,1] = comb[:,0]

    S = Suc / [N1, N2, N3]
    for shift in comb2[1:]:
        newcell = Suc / [N1, N2, N3] + shift 
        S = np.vstack((S, newcell))
    
    R0 = (H @ S.T).T#S @ H
    R0_repeat = np.repeat(R0,3,axis=0)
    
    # masses
    repeated_masses = np.array([])
    repeated_masses_for_ani = np.array([])
    for i in range(len(Masses)):
        mass = Masses[i]

        n = n_atom_primitive_cell[i]
        nprim = n_atom_primitive_cell[i]
        
        m = np.repeat(mass, N1N2N3*3*n)
        m_ani = np.repeat(mass,nprim*3)
        
        repeated_masses = np.concatenate((repeated_masses,m))
        repeated_masses_for_ani = np.concatenate((repeated_masses_for_ani,m_ani))
        
    masses = np.array(repeated_masses).flatten()
    masses_for_animation = np.array(repeated_masses_for_ani).flatten()
    
    return np.sum(n_atom_primitive_cell), n_atom_primitive_cell, Masses,  huc, Suc, Ruc, H, S, R0, R0_repeat, masses, masses_for_animation

def read_SPOSCAR_and_masses(file, n_atom_primitive_cell, Masses, N1, N2, N3):
    unrelaxed_Scell = np.genfromtxt(file, max_rows=1).reshape((3,3))
    conv = np.genfromtxt(file, skip_header=1, max_rows=1)
    A_to_bohr = 1#1.88973
    H = np.genfromtxt(file,skip_header=2, max_rows=3).T * conv * A_to_bohr
    # natuc, N1, N2, N3 = np.genfromtxt(file, skip_header=6, max_rows=1)
    S = np.genfromtxt(file, skip_header=8)
    
    
    
    N = len(S[:,0])
    tot_atoms_primitive = int(np.sum(n_atom_primitive_cell))
    N1N2N3 = int(N/tot_atoms_primitive)
    
    # #your default units are Bohrs
    # if (conv==1.0 or conv==1):
    #     conv_factor = 1.88973
    # else:
    #     conv_factor = 1
            
    R0 = (H @ S.T).T #Scells
    
    Ruc = np.zeros((tot_atoms_primitive,3))
    huc = H/[N1,N2,N3]#*conv_factor
    c = 0
    for i in range(len(n_atom_primitive_cell)):
        n = n_atom_primitive_cell[i]
        for j in range(n):
            Ruc[c+j] = R0[c+j]
        c = c + j+1
    Suc = np.dot(np.linalg.inv(huc), Ruc.T).T
    R0_repeat = np.repeat(R0,3,axis=0)
    
    
    repeated_masses = np.array([])
    repeated_masses_for_ani = np.array([])
    for i in range(len(Masses)):
        mass = Masses[i]

        n = n_atom_primitive_cell[i]
        nprim = n_atom_primitive_cell[i]
        
        m = np.repeat(mass, N1N2N3*3*n)
        m_ani = np.repeat(mass,nprim*3)
        
        repeated_masses = np.concatenate((repeated_masses,m))
        repeated_masses_for_ani = np.concatenate((repeated_masses_for_ani,m_ani))
        
    masses = np.array(repeated_masses).flatten()
    masses_for_animation = np.array(repeated_masses_for_ani).flatten()
    
    return unrelaxed_Scell, huc, Suc, Ruc, H, S, R0, R0_repeat, masses, masses_for_animation


def get_commensurate_kpath(file, N1,N2,N3, N1_,N2_,N3_, kinput_scaled, labels):
    # =============================================================================
    #   Brillouin zone 
    conv = np.genfromtxt(file, skip_header=1, max_rows=1, usecols=(0))
    h = np.genfromtxt(file,skip_header=2, max_rows=3, usecols=(0,1,2)).T * conv
    S = np.genfromtxt(file, skip_header=8)
    
    # #your default units are Bohrs, but phonopy's are A
    # if (conv==1.0 or conv==1):
    #     conv_factor = 1.88973
    # else:
    #     conv_factor = 1
    conv_factor = 1
        
    a1,a2,a3 = h[:,0]*conv_factor/N1,h[:,1]*conv_factor/N2,h[:,2]*conv_factor/N3
    
    c = 2*np.pi
    
    V = np.dot(a1,np.cross(a2,a3))
    b1 = c*np.cross(a2,a3)/V
    b2 = c*np.cross(a3,a1)/V
    b3 = c*np.cross(a1,a2)/V
    Hk = np.vstack((b1,b2,b3)).T
    
    b1_mod = np.linalg.norm(b1)
    b2_mod = np.linalg.norm(b2)
    b3_mod = np.linalg.norm(b3)
    b_mod = [b1_mod,b2_mod,b3_mod]
    kinput_real = np.multiply(b_mod,np.array(kinput_scaled))
    #Compute all possible k points
    x1 = np.arange(0,N1_+1)/N1_
    x2 = np.arange(0,N2_+1)/N2_
    x3 = np.arange(0,N3_+1)/N3_
    comb = np.array(np.meshgrid(x1,x2,x3)).T.reshape(-1,3)
    #a1 = np.multiply(comb,b1)
    #a2 = np.multiply(comb,b2)
    #a3 = np.multiply(comb,b3)
    #kpoints = a1+a2+a3
    allkpoints_scaled = comb
    allkpoints = np.multiply(b_mod,comb)
    # =============================================================================
    
    
    # =============================================================================
    # Compute directions <x y z>
    directions_scaled = []
    directions = []
    for i in range(0,len(kinput_scaled)-1):
        if(kinput_scaled[i] not in allkpoints_scaled):
            print('The k point '+str(kinput_scaled[i])+' provided is not compatible with the supercell. \nTry again :)')
        num = 1/np.max(np.abs(kinput_scaled[i]-kinput_scaled[i+1]))
        mod = np.linalg.norm(kinput_scaled[i]-kinput_scaled[i+1])
        directions_scaled.append((kinput_scaled[i]-kinput_scaled[i+1])*num)
        directions.append((kinput_scaled[i]-kinput_scaled[i+1])/mod)
    # =============================================================================
    
    # =============================================================================
    # Remove kpoints already input
    indexes = []
    for i in range(len(allkpoints_scaled)):
        for kpoint in kinput_scaled:
            if(np.array_equal(allkpoints_scaled[i],kpoint)):
                indexes.append(i)
    allkpoints_scaled_no = np.delete(allkpoints_scaled,indexes,axis=0)
    # =============================================================================
    
    # =============================================================================
    # Look for other k points in the same path
    kdef = kinput_real
    kdef_scaled = kinput_scaled
    x_labels = labels
    count = 0
    for index in range(0,len(directions)): #iterating over directions
        count = count+1
        direction = directions[index]
        
        if (all(direction <= np.array([0,0,0]))):
            for kpoint in allkpoints_scaled_no:
                diff = kinput_scaled[index]-kpoint
                mod = np.linalg.norm(diff)
                actual_direction = diff/mod
                if(np.array_equal(np.round(actual_direction,9),np.round(direction,9)) and all(np.abs(diff)<=np.abs(kinput_scaled[index+1]-kinput_scaled[index]))):
#                    kdef = np.insert(kdef,count,np.dot(h,kpoint),axis=0)   
                    kdef_scaled = np.insert(kdef_scaled,count,kpoint,axis=0)
                    x_labels = np.insert(x_labels,count,' ')
                    count = count+1 
        else:
            for kpoint in allkpoints_scaled_no[::-1]:
                diff = kinput_scaled[index]-kpoint
                mod = np.linalg.norm(diff)
                actual_direction = diff/mod
                if(np.array_equal(np.round(actual_direction,9),np.round(direction,9)) and all(np.abs(diff)<=np.abs(kinput_scaled[index+1]-kinput_scaled[index]))):
#                    kdef = np.insert(kdef,count,np.dot(h,kpoint),axis=0)
                    kdef_scaled = np.insert(kdef_scaled,count,kpoint,axis=0)
                    x_labels = np.insert(x_labels,count,' ')
                    count = count+1 

    # =============================================================================
    
    kdef_scaled = np.array(kdef_scaled)
    kdef = np.dot(Hk,kdef_scaled.T).T
    Nqpoints = len(kdef)
    
    # =============================================================================
    #  fake k points only for plotting, projection
    directionsdef = []
    for i in range(0,len(kdef_scaled)-1):
        directionsdef.append((kdef[i]-kdef[i+1]))
    kk = np.zeros(len(kdef_scaled))
    for i in range(1,len(kk)):
        kk[i] = kk[i-1]+(np.linalg.norm(directionsdef[i-1]))
    # =============================================================================
    
    return Nqpoints, kdef, kdef_scaled, kk, x_labels, Hk


def get_kpath_many(kinput, Hk, npoints=20):
    ks_scal = np.array([0,0,0])
    distances, dist = [], 0
    for i in range(len(kinput)-1):
        this_k = kinput[i]
        next_k = kinput[i+1]
        diff = next_k - this_k
        increment = diff/npoints
        kpoints_in_between = np.outer(increment, np.arange(npoints+1)).T + this_k
        distance = np.linalg.norm(np.dot(Hk,(kpoints_in_between-this_k).T).T, axis=1) + dist
        dist = distance[-1]
        distances.append(distance[0:-1])
        ks_scal = np.vstack((ks_scal,kpoints_in_between[:-1,:]))
        
        
    ks_scal = np.vstack((ks_scal, kinput[-1]))
    ks_scal = ks_scal[1::,:]
    
    distances = np.array(distances).flatten()
    distances = np.concatenate((distances, [distance[-1]]))

    
    ks = np.dot(Hk, ks_scal.T).T
    return ks_scal, ks, distances



def get_eigvals_eigvec(D):
    eigvals, eigvecs = np.linalg.eigh(D)
    idx = np.argsort(eigvals)
    eigvals, eigvecs = eigvals[idx], eigvecs[:,idx]
    omegas = np.sqrt(eigvals, dtype=complex)/(2*np.pi)
    omegas = omegas.real - omegas.imag
    return eigvals, eigvecs, omegas

def get_eigvals(D):
    eigvals = np.linalg.eigvalsh(D)
    idx = np.argsort(eigvals)
    eigvals = eigvals[idx]
    omegas = np.sqrt(eigvals, dtype=complex)/(2*np.pi)
    omegas = omegas.real - omegas.imag
    return eigvals, omegas

def get_D(k, K,N1,N2,N3,R0,masses,tot_atoms_uc, H):
    """
    New version of get_D, two times faster than get_D_old. Highly vectorised.
    
    builds the dynamical matrix
    expects forces in 1/amu * ev / A**2
    returns Thz**2
    """
    N1N2N3 = N1 * N2 * N3
    N = N1N2N3*tot_atoms_uc
    
    Scells, Rnew = R_matrix(N1,N2,N3,tot_atoms_uc, R0, H)
    #prepare kdotr
    exp_coeff = np.zeros((tot_atoms_uc*3,N*3), dtype=complex)
    for i in range(tot_atoms_uc):
        R = Rnew[:,i*3:i*3+3]
        kdotR = np.exp(1j*np.dot(R,k))
        exp_coeff[i*3,:] = kdotR
        exp_coeff[i*3+1,:] = kdotR
        exp_coeff[i*3+2,:] = kdotR
    
    mass_coeff = 1/np.sqrt(np.outer(masses, np.tile(masses, N1N2N3)))
    Dall = mass_coeff*K*exp_coeff
    
    # Da = np.reshape(Dall, (tot_atoms_uc*3,tot_atoms_uc*3,N1N2N3))
    # D = np.sum(Da, axis=2)
    # Da = np.reshape(Dall, (N1N2N3, tot_atoms_uc*3, tot_atoms_uc*3))
    # D = np.sum(Da, axis=0)
    # D = np.zeros((tot_atoms_uc*3, tot_atoms_uc*3), dtype=complex)
    # for i in range(8):
    #     D += Dall[:,i*12:(i+1)*12]
    
    Da = np.reshape(Dall, (tot_atoms_uc*3,N,3))
    D = np.zeros((tot_atoms_uc*3, tot_atoms_uc*3), dtype=complex)
    for j in range(tot_atoms_uc):
        # print(j,N,tot_atoms_uc*3)
        D[:, j*3:j*3+3] = np.sum(Da[:,j:N:tot_atoms_uc,:], axis=1)
    
    # Da = np.reshape(Dall, (tot_atoms_uc*3,N,3))
    # D = np.zeros((tot_atoms_uc*3, tot_atoms_uc*3), dtype=complex)
    # for j in range(tot_atoms_uc*3):
    #     # print(j,N,tot_atoms_uc*3)
    #     D[:, j:j+1] = np.sum(Dall[:,j::tot_atoms_uc*3], axis=1).reshape((12,1))
        
    return (D+D.conj().transpose())/2*0.964*10**(4)


def get_Scells(H, R0):
    N = len(R0)
    x1 = np.arange(-1,2)
    comb = np.array(np.meshgrid(x1,x1,x1)).T.reshape(-1,3)
    displ = np.dot(H, comb.T).T
    Scells = np.zeros((27, N, 3))
    for c in range(27):
        Scells[c] = R0 + displ[c]     
    return Scells

def R_matrix(N1,N2,N3,tot_atoms_uc,R0, H):
    """
    returns the R matrix
    """
    N1N2N3 = N1 * N2 * N3
    N = len(R0[:,0])
    Scells = get_Scells(H, R0)
    
    
    R_matrix_old = np.zeros((tot_atoms_uc*3,N*3))
    R_matrix_new = np.zeros((N*3,tot_atoms_uc*3))
    count = 0
    for i in range(tot_atoms_uc):
        atom_origin = R0[i]
        row = []
        for j in range(N):
            dist_Scells_vec = Scells[:,j,:] - atom_origin
            dist_Scells = np.linalg.norm(dist_Scells_vec, axis=1)
            found_min_dist = np.argwhere(dist_Scells == np.min(dist_Scells, axis=0))
            found_min_dist_0 = found_min_dist[0]
            row.append((Scells[found_min_dist_0,j,:] - atom_origin).flatten())
        row = np.array(row, dtype=object)
        repeated_row = np.tile(row.flatten(),(3,1))
        R_matrix_old[count:count+3,:] = repeated_row
        # R_matrix_new[count_new] = 
        count =  count + 3
        R_matrix_new[:,i*3:i*3+3] = np.repeat(row.flatten().reshape(N,3),3,0)
        
    return Scells, R_matrix_new# *0.529177249

def R_matrix_multiplicity(N1,N2,N3,tot_atoms_uc,R0, H, tolerance=1.01):
    """
    returns the R matrix with multiplicities!
    """
    N1N2N3 = N1 * N2 * N3
    N = len(R0[:,0])
    Scells = get_Scells(H, R0)
    # Scells2 = get_Scells2(H, S0)    
    
    R_matrix_new = []

    count = 0
    for i in range(tot_atoms_uc):
        atom_origin = R0[i]
        row = []
        for j in range(N):
            dist_Scells_vec = Scells[:,j,:] - atom_origin
            dist_Scells = np.linalg.norm(dist_Scells_vec, axis=1)
            min_dist = np.min(dist_Scells, axis=0)
            found_min_dist = np.argwhere( dist_Scells <= tolerance*min_dist)
            row.append(Scells[found_min_dist,j,:] - atom_origin)
        row = np.array(row, dtype=object)
        R_matrix_new.append(row)
    
    return R_matrix_new# *0.529177249

def get_D_multiplicity(k, K,N1,N2,N3,R0,masses,tot_atoms_uc, H):
    """
    New version of get_D, with multiplicity. Eigenvectors should be fine now.
    Its a total delirium.
    
    builds the dynamical matrix
    expects forces in 1/amu * ev / A**2
    returns Thz**2
    """
    N1N2N3 = N1 * N2 * N3
    N = N1N2N3*tot_atoms_uc
    
    Rnew = R_matrix_multiplicity(N1,N2,N3,tot_atoms_uc, R0,  H)
    #prepare kdotr
    exp_coeff = np.zeros((tot_atoms_uc*3,N*3), dtype=complex)
    for i in range(tot_atoms_uc):
        R = Rnew[i]
        for j in range(N):
            R_this_atom = R[j][:,0,:]
            multiplicity = len(R_this_atom)
            exp_phases = np.exp(1j*np.dot(R_this_atom, k))
            exp_phase = np.sum(exp_phases)/multiplicity
            # exp_phase = exp_phases[0]
            
            exp_coeff[i*3,j*3:j*3+3] = exp_phase
            exp_coeff[i*3+1,j*3:j*3+3] = exp_phase
            exp_coeff[i*3+2,j*3:j*3+3] = exp_phase
        
    mass_coeff = 1/np.sqrt(np.outer(masses, np.repeat(masses, N1N2N3)))
    Dall = mass_coeff*K*exp_coeff
    Da = np.reshape(Dall, (tot_atoms_uc*3,N,3))
    D = np.zeros((tot_atoms_uc*3, tot_atoms_uc*3), dtype=complex)
    for j in range(tot_atoms_uc):
        # print(j,N,tot_atoms_uc*3)
        D[:, j*3:j*3+3] = np.sum(Da[:,j:N:tot_atoms_uc,:], axis=1)
        
    return (D+D.conj().transpose())/2*0.964*10**(4) 



def save_freqs_and_eigvecs(x, kk, labels, frequencies_list, eigvecs_list, appendix):
    ndofs = len(frequencies_list[:,0])
    with open('frequencies'+appendix, 'w') as f:
        f.write('# Phonon frequencies. (Nkps x natuc*3+1) matrix. The first column is x, the other columns are the frequencies.\n')
        f.write('# commensurate path: {} \n'.format(','.join(list(map(str, np.around(kk,3).tolist())))))
        f.write('# labels: {} \n'.format(','.join(list(labels))))
    with open('frequencies'+appendix, 'ab') as f:
        np.savetxt(f, np.hstack((np.expand_dims(x,1),frequencies_list.T)))
        
    with open('eigvecs'+appendix, 'w') as f:
        f.write('# Phonon eigenvectors along the path given by the user in phonon_calc.py.It is a (Nkpoints*natuc*3 x natuc*3*2) matrix. Real and imaginary parts are in alternating columns.\n\
                # Example of loading with Python:\n\
                #   import numpy as np\n\
                #   matrix = np.loadtxt(`band_eigvecs`, comments=[`#`])\n\
                #   eigvecs = matrix[:,0::2] + 1j* matrix[:,1::2]\n\
                #   eigvecs = eigvecs.reshape((Nkps,natuc*3,natuc*3))\n')

    with open('eigvecs'+appendix, 'ab') as f:
        np.savetxt(f, eigvecs_list.reshape((-1,ndofs)).view(float))
    return



