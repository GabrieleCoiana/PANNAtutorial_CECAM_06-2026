#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 16:20:45 2026

@author: gcoiana
"""
import numpy as np
import matplotlib.pyplot as plt

metricsfile = 'train_diamond_small/metrics.dat'
A = np.genfromtxt(metricsfile, skip_header=1)
epoch,step,e_MAE,F_MAE,val_e_MAE,val_F_MAE = A.T
# epoch,step,e_MAE,F_MAE,e_RMSE, F_RMSE, val_e_MAE,val_F_MAE, val_RMSE, val_F_RMSE = A.T


fig, (ax, axf) = plt.subplots(1,2, sharex=True)
#fig = plt.figure(dpi=300)
#gs = fig.add_gridspec(1,2, wspace=0)
#ax,axf = gs.subplots(sharex=True)

# MAE
ax.plot(step/1e3, e_MAE*1000, alpha=.5) 
axf.plot(step/1e3, F_MAE*1000, alpha=.5)
ax.scatter(step/1e3, val_e_MAE*1000, s=5,  alpha=1) 
axf.scatter(step/1e3, val_F_MAE*1000, s=5, alpha=1)
#ax.legend()


ax.set_xscale('log')
ax.set_ylabel('MAE [mev/atom]')
axf.set_ylabel('MAE [mev/A]')
axf.yaxis.set_label_position("right")
axf.set_xlabel('steps/1000'), ax.set_xlabel('steps/1000')
ax.set_title('Energies')
axf.set_title('Forces')
fig.suptitle('LATTE')
