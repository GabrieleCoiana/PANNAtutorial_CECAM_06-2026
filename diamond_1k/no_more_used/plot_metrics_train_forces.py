# -*- coding: utf-8 -*-
"""
Created on Thu Apr 11 11:16:39 2024

@author: Gabriele Coiana
"""
import numpy as np
import matplotlib.pyplot as plt

parfolder = './'
# folders = ['train1','train2','train3','train4','train5','train6_ec1_rc4_lr0001_large']
# labels = ['-:a,a', '+:ab,ab', '+:a,ab,b', '+:ab,abc,bc', '+:a,a,b,b', '+:a,ab,bc,cd,d']
# folders = ['train_piccinin-drautz','train_piccinin-drautz_fstrategy']
# labels = ['1', '2'] #-:a,a:ab,ab:a,ab,b:ab,abc,bc:a,a,b,b
# folders = ['train6','train6_ec10','train6_ec10_sig05','train6_ec10_small','train6_ec1_rc8_small','train6_ec10_rc8_small','train6_ec100_rc8_small']
# folders = ['train6_new_dataset_lr0001', 'train6_new_dataset_lr001']
# folders = ['train6_ec1_rc4_lr0001_large','train6_ec10_rc4_lr0001_large','train6_ec1_rc4_lr001_large','train6_ec10_rc4_lr001_large','train6_ec10_rc4_lrv_large_64_32_1', 'train6_ec10_rc4_lrv_large','train6_clever', 'train6_clever2',]
# folders = ['train6_ec1_rc4_lr0001_mid','train6_ec10_rc4_lr0001_mid', 'train6_ec1_rc4_lr001_mid','train6_ec10_rc4_lr001_mid','train6_ec10_rc4_lrv_mid', 'train6_ec10_rc4_lrv_mid_256_128_1']
# folders = ['train6_ec1_rc4_lr0001_small','train6_ec10_rc4_lr0001_small','train6_ec1_rc4_lr001_small','train6_ec10_rc4_lr001_small','train6_ec10_rc4_lrv_small','train6_ec10_rc4_lrv_small_256_128_1']
# folders = ['train6_ec1_rc4_lr0001_4body','train6_ec10_rc4_lr0001_4body','train6_ec1_rc4_lr001_4body','train6_ec10_rc4_lr001_4body','train6_ec10_rc4_lrv_4body','train6_ec10_rc4_lrv_4body_256_128_1']
# folders = ['train6_ec10_rc4_lr0001_small','train6_ec10_rc4_lr0001_4body', 'train6_ec10_rc4_lr0001_mid',  'train6_ec10_rc4_lr0001_large', ]
# folders = ['train6_ec10_rc4_lrv_small','train6_ec10_rc4_lrv_4body', 'train6_ec10_rc4_lrv_mid',  'train6_ec10_rc4_lrv_large', ]
# folders = ['train6_ec01_rc4_lr0001_4body','train6_ec1_rc4_lr0001_4body','train6_ec5_rc4_lr0001_4body','train6_ec10_rc4_lr0001_4body','train6_ec20_rc4_lr0001_4body','train6_ec50_rc4_lr0001_4body','train6_ec100_rc4_lr0001_4body']
# folders = ['train6_ec10_rc4_lrv_small_256_128_1','train6_ec10_rc4_lrv_4body', 'train6_ec10_rc4_lrv_mid']
folders = ['train_MgO_sr']
labels = folders

fig = plt.figure(dpi=300)
gs = fig.add_gridspec(1,2, wspace=0)
ax,axf = gs.subplots(sharex=True)
for i,folder in enumerate(folders):
    file = folder + '/metrics.dat'
    A = np.genfromtxt(file, skip_header=1)
    
    # # this is for no forces
    # epoch,  e_MAE, F_MAE, e_RMSE, F_RMSE, loss = A[:,0], A[:,1], A[:,2], A[:,3], A[:,4], A[:,5]
    # val_e_MAE, val_F_MAE, val_e_RMSE, val_F_RMSE, val_loss =  A[:,6], A[:,7], A[:,8], A[:,9], A[:,10]
    
    # # this is for forces
    # epoch, step, e_MAE, F_MAE, e_RMSE, F_RMSE = A[:,0], A[:,1], A[:,2], A[:,3], A[:,4], A[:,5]
    # val_e_MAE, val_F_MAE, val_e_RMSE, val_F_RMSE =  A[:,6], A[:,7], A[:,8], A[:,9]
    
    epoch,step,e_MAE,F_MAE,val_e_MAE,val_F_MAE = A.T
    
    
    if i in [27]:
        alpha=.1
    else:
        alpha=.9
    # MAE
    ax.plot(step/1e3, e_MAE*1000, label='train '+ labels[i][20:], alpha=alpha) #'training '+folder
    axf.plot(step/1e3, F_MAE*1000, label=file, alpha=alpha)
    ax.scatter(step/1e3, val_e_MAE*1000, s=5,  alpha=alpha) #'validation ' + folder
    axf.scatter(step/1e3, val_F_MAE*1000, s=5, alpha=alpha)
    
    # # RMSE
    # ax.plot(epoch, e_RMSE*1000, label='train '+ labels[i], alpha=alpha) #'training '+folder
    # axf.plot(epoch, F_RMSE*1000, label=file, alpha=alpha)
    # ax.scatter(epoch, val_e_RMSE*1000, s=5,  alpha=alpha) #'validation ' + folder
    # axf.scatter(epoch, val_F_RMSE*1000, s=5, alpha=alpha)
    
    ax.legend()
    

# ax.set_yscale('log'), axf.set_yscale('log')
# axf.set_xscale('log')
axf.tick_params(left=False, labelleft=False, right=True, labelright=True)
# axf.axhline(250, c='r', ls='--', label='force threshold')
# ax.axhline(25, c='b', ls='--', label='energy threshold')
ax.set_ylabel('MAE [mev/atom]')
axf.set_ylabel('MAE [mev/A]')
axf.yaxis.set_label_position("right")
axf.set_xlabel('steps/1000'), ax.set_xlabel('steps/1000')
ax.set_title('Energies')
axf.set_title('Forces')
fig.suptitle('LATTE')




