#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 24 11:19:02 2024

@author: yjadvance
"""

from model import VGT, ProposalSlots, Regressor, DebugImage
import utils

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data_utils
import os
import time
import argparse


#####Training loops
def TrainStage1(train_x,train_y,num_genes,device,stage1_model_f,save_prefix):
    ###Stage 1: Cell identification using AGFT
    train = data_utils.TensorDataset(train_x,train_y.to(device))
    train_loader = data_utils.DataLoader(train, batch_size=num_batch)

    image_shape_spot=(num_batch,3,patch_size,patch_size)
    model = VGT(nchw=image_shape_spot,n_batches=num_batch,patch_size=patch_size, n_blocks = 1, hidden_d =n_hidden, n_genes=num_genes, n_heads =n_heads,device=device,debug_info=gene_img_save_path)

    training_time = time.time()
    if args.stage1_reuse==1 and os.path.isfile(stage1_model_f):
        model.load_state_dict(torch.load(stage1_model_f,map_location='cpu'),strict=True)
        model=utils.ToDevice(model,device)
        print('stage-1 model loaded from: ',stage1_model_f,' (training skipped)')
    else:
        if args.stage1_reuse==1:
            print('no saved stage-1 model at ',stage1_model_f,', training it')
        model=utils.ToDevice(model,device)
        optimizer=optim.Adam(model.parameters(),lr=0.001)
        criterion = nn.MSELoss()

        print('Entering training session')
        test_loss=[]
        for i in range(num_epochs):
            cur_test_loss=0
            for idx, (x,y) in enumerate(train_loader):

                model.train()
                optimizer.zero_grad()
                model_output,attention=model(x,status='step1',epoch_cur=i,batch_idx=idx)
                loss = criterion(model_output,y)
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    model_output,attention=model(x,status='step1',epoch_cur=i,batch_idx=idx)
                    cur_test_loss+=criterion(model_output,y).item()
            test_loss.append(cur_test_loss)
            print('Epoch: '+str(i)+', loss: '+str(cur_test_loss))
        torch.save(model.module.state_dict(),stage1_model_f)

    ###Get the proposals from AGFT
    print('Get the interesting points')
    proposals=utils.GetProposals(model,train_loader)
    print('Proposal obtined with time: ',time.time()-training_time)

    '''
    Currently, we have proposals in the one image.

    Now give each proposal its slot: a label is kept unless it is smaller than size_filter pixels.
    '''
    object_labeled_mask=torch.cat(proposals)
    cell_to_index_all,slot_index,detected_cell_mask=ProposalSlots(object_labeled_mask,size_filter=size_filter)
    max_num_cells=slot_index.size(1)
    print('Proposals: ',int(detected_cell_mask.sum()),' in ',len(cell_to_index_all),' spots, max per spot: ',max_num_cells)

    for i in range(len(proposals)):
        if i in [0,1,2,3,4,5,6,7,8,9,10]:
            preprocessed_output_img=proposals[i][0]*torch.isin(proposals[i][0],slot_index[i*num_batch][slot_index[i*num_batch]>=0].float())
            DebugImage(preprocessed_output_img,'postprocessed',i,0,gene_img_save_path,mode='nearest')

    utils.SaveIntermediate(save_prefix+'_intermediate.h5',object_labeled_mask,slot_index,size_filter,patch_size,grid,n_rows,n_cols,num_batch)
    return object_labeled_mask,slot_index,detected_cell_mask


def TrainStage2(train_y,frames,object_labeled_mask,slot_index,detected_cell_mask,num_genes,device,save_prefix):
    ###Stage 2: Solve the multiple-instance multiple target regression problem
    train_x_frame=torch.from_numpy(frames).float()
    train_x_frame=train_x_frame.permute(0,3,1,2)
    image_shape_frame=(stage2_batch,3,grid+2*box_margin,grid+2*box_margin)
    max_num_cells=slot_index.size(1)

    torch.manual_seed(seed)
    train = data_utils.TensorDataset(train_x_frame, train_y, object_labeled_mask, slot_index, detected_cell_mask)
    train_loader = data_utils.DataLoader(train, batch_sampler=utils.CellBoundBatches(detected_cell_mask.sum(dim=1).numpy(),max_spots=stage2_batch,max_cells=stage2_cells,seed=seed))
    eval_loader = data_utils.DataLoader(train, batch_size=stage2_batch)

    model_reg = Regressor(nchw=image_shape_frame,patch_size=grid,box_margin=box_margin,n_genes=num_genes,max_num_cells=max_num_cells,width=stage2_width,device=device,largest_remainder=largest_remainder)
    model_reg.to(device)

    print('Run regression per object')
    criterion = nn.HuberLoss(reduction='none')
    optimizer=optim.Adam(model_reg.parameters(),lr=reg_lr)

    regression_time=time.time()
    test_loss=[]
    for i in range(num_epochs_2nd):
        cur_test_loss=0

        for idx, (x,y,cur_object_labeled_mask,cur_slot_index,cur_detected_cell_mask) in enumerate(train_loader):

            x=x.to(device)
            y=y.to(device)
            cur_object_labeled_mask=cur_object_labeled_mask.to(device)
            cur_slot_index=cur_slot_index.to(device)
            cur_detected_cell_mask=cur_detected_cell_mask.to(device)

            optimizer.zero_grad()
            model_reg.train()

            model_output, cell=model_reg(x,None,y,cur_detected_cell_mask=cur_detected_cell_mask,epoch_cur=i,batch_idx=idx,object_labeled_mask=cur_object_labeled_mask,slot_index=cur_slot_index)

            loss = criterion(model_output,y)
            loss = loss.mean()
            loss.backward()
            optimizer.step()
            cur_test_loss+=loss.item()

        test_loss.append(cur_test_loss)
        print('Epoch: '+str(i)+', loss: '+str(cur_test_loss))
    print('Regression done with time: ',time.time()-regression_time)
    torch.save(model_reg.state_dict(),save_prefix+'_stage2_model.pt')

    ###Single cell profiling
    print('Recover single cells')
    object_level_expressions_record_all_temp=[]
    model_reg.eval()
    with torch.no_grad():
        for idx, (x,y,cur_object_labeled_mask,cur_slot_index,cur_detected_cell_mask) in enumerate(eval_loader):

            x=x.to(device)
            y=y.to(device)
            cur_object_labeled_mask=cur_object_labeled_mask.to(device)
            cur_slot_index=cur_slot_index.to(device)
            cur_detected_cell_mask=cur_detected_cell_mask.to(device)

            model_output, cell=model_reg(x,None,y,cur_detected_cell_mask=cur_detected_cell_mask,batch_idx=idx,object_labeled_mask=cur_object_labeled_mask,slot_index=cur_slot_index)

            object_level_expressions_record_all_temp.append(cell.detach().cpu())

    object_level_expressions_record_all=torch.cat(object_level_expressions_record_all_temp)
    return object_level_expressions_record_all


#####

#####Input related arguments. These are required and should be considered
parser=argparse.ArgumentParser(description='st2sc: single-cell expression from spot counts and H&E')
parser.add_argument('--data_dir',default=os.environ.get('DATA_DIR','./test_data'),help='folder with generated_data.h5')
parser.add_argument('--stage1_epochs',type=int,default=int(os.environ.get('NUM_EPOCHS',100)),help='stage-1 training epochs')
parser.add_argument('--stage2_epochs',type=int,default=int(os.environ.get('NUM_EPOCHS_2ND',100)),help='stage-2 training epochs')
parser.add_argument('--first_step',type=int,default=int(os.environ.get('FIRST_STEP',1)),help='1 runs stage 1; 0 loads the proposals and their slots a previous run saved')
parser.add_argument('--stage1_reuse',type=int,default=0,help='1 reloads a saved stage-1 model instead of training it, when the file exists')
parser.add_argument('--stage1_model',default='',help='saved stage-1 model to reload (default: the one this run saves)')
parser.add_argument('--experiment_type',default='visium',choices=['sim','visium'],help='Which type of experiment: sim (the small part of the real data, generated_data.h5) or visium (a standard Visium sample, the files of the --visium_* arguments) (default: visium)')
parser.add_argument('--experiment_name',default='Run',help='Name of experiment: the output folder is ./AGFT_<data folder>_<experiment_name> and its files are <experiment_name>_*')

###Visium input files (--experiment_type visium).  Every file is named by its own path; nothing is looked up in a folder.
parser.add_argument('--visium_image',default='',help='Visium: the full-resolution H&E image Space Ranger was run on (TIFF / BigTIFF, or PNG / JPG); the only image that is read')
parser.add_argument('--visium_counts',default='',help='Visium: filtered_feature_bc_matrix.h5, the spot x gene counts')
parser.add_argument('--visium_positions',default='',help='Visium: spatial/tissue_positions.csv (Space Ranger >= 2.0) or spatial/tissue_positions_list.csv (older)')
parser.add_argument('--visium_scalefactors',default='',help='Visium: spatial/scalefactors_json.json')

#####Model parameter related arguments.
parser.add_argument('--seed',type=int,default=int(os.environ.get('SEED',0)))
parser.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu',help='device to run on, e.g. cuda:0, cuda:1 or cpu (default: cuda:0 when a GPU is available, otherwise cpu)')

###Stage 1: Vision-Gene Transformer and attention gradient flow tracking (the stage-1 patch size comes with the data)
parser.add_argument('--num_batch',type=int,default=5,help='stage 1: spots per training step')
parser.add_argument('--n_heads',type=int,default=3,help='stage 1: attention heads')
parser.add_argument('--n_hidden',type=int,default=12,help='stage 1: hidden size of the transformer (a multiple of n_heads)')
parser.add_argument('--n_hvg',type=int,default=100,help='stage 1: number of most variable genes it is trained on; 0 uses all genes')
parser.add_argument('--size_filter',type=int,default=10,help='proposals smaller than this many pixels are dropped (0 keeps all); applied when stage 1 runs, --first_step 0 takes the saved slots as they are')

###Stage 2: regressors
parser.add_argument('--stage2_batch',type=int,default=8,help='stage 2: at most this many spots per training step')
parser.add_argument('--stage2_cells',type=int,default=1200,help='stage 2: at most this many proposals per training step')
parser.add_argument('--stage2_width',type=int,default=24,help='stage 2: width of the feature extractor (a multiple of 8)')
parser.add_argument('--largest_remainder',type=int,default=1,help='stage 2: 1 hands the spot counts out as whole numbers (largest remainder); 0 leaves every cell its fractional share')
parser.add_argument('--box_margin',type=int,default=None,help='stage 2: pixels around each spot box.  Default: 32 for sim, the margin of the frames stored with the data; for visium it is read from the data, the margin that makes the frame one spot pitch wide')
parser.add_argument('--reg_lr',type=float,default=0.003,help='stage 2: learning rate')

###Visium data preparation (--experiment_type visium)
parser.add_argument('--visium_spot_um',type=float,default=65.0,help='Visium: diameter of a spot in um, the length that spot_diameter_fullres of scalefactors_json.json spans in pixels; it gives the microns per pixel')
parser.add_argument('--visium_patch_size',type=int,default=45,help='Visium: pixels of the spot box on the grid both stages work on')
parser.add_argument('--visium_rotate_k',type=int,default=0,help='Visium: only for an image file that is stored turned against the spot positions: the np.rot90 turns that put it right, or -1 to find them from the image and the positions.  0 (default) uses the image as it is')
parser.add_argument('--visium_min_counts',type=int,default=0,help='Visium: spots with fewer total counts than this are dropped')
parser.add_argument('--visium_n_spots',type=int,default=0,help='Visium: keep only the first n spots (a quick test run); 0 keeps all')

args=parser.parse_args()

DATA_DIR=args.data_dir
seed=args.seed
first_step = args.first_step==1
num_epochs=args.stage1_epochs
num_epochs_2nd=args.stage2_epochs
num_batch=args.num_batch
n_heads=args.n_heads
n_hidden=args.n_hidden
size_filter=args.size_filter
stage2_batch=args.stage2_batch
stage2_cells=args.stage2_cells
stage2_width=args.stage2_width
largest_remainder=args.largest_remainder==1
box_margin=args.box_margin
if box_margin is None and args.experiment_type=='sim':
    box_margin=32
reg_lr=args.reg_lr

#####
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
device=args.device


#####Data
###Everything that reads generated_data.h5 (the spot layout included) stays inside the sim branch, so a Visium folder never opens it.
if args.experiment_type=='sim':
    train_x,train_y,image,gene_names,spot_ids,layout,grid,n_rows,n_cols,patch_size=utils.LoadDataset(DATA_DIR)
    frames,frames_f=utils.LoadFrames(DATA_DIR,image,grid,n_rows,n_cols,box_margin)
    data_name=os.path.basename(os.path.abspath(DATA_DIR))
elif args.experiment_type=='visium':
    train_x,train_y,frames,gene_names,spot_ids,visium=utils.LoadVisium(args.visium_image,args.visium_counts,args.visium_positions,args.visium_scalefactors,
                                                                         args.visium_patch_size,args.visium_spot_um,box_margin,rotate_k=args.visium_rotate_k,
                                                                         min_counts=args.visium_min_counts,n_spots=args.visium_n_spots)
    box_margin=visium['box_margin']
    patch_size=args.visium_patch_size
    grid=patch_size
    n_rows,n_cols=0,0
    data_name=os.path.basename(os.path.dirname(os.path.abspath(args.visium_image)))
num_genes=train_y.shape[1]
gene_img_save_path='./AGFT_'+data_name+'_'+args.experiment_name
save_prefix=os.path.join(gene_img_save_path,args.experiment_name)
os.makedirs(gene_img_save_path,exist_ok=True)
os.makedirs(os.path.join(gene_img_save_path,'attention_sum'),exist_ok=True)
stage1_genes=utils.HighlyVariable(train_y.numpy(),args.n_hvg) if args.n_hvg else np.arange(num_genes)
print('Data: ',data_name,', spots: ',train_x.shape[0],', genes: ',num_genes,', stage-1 genes: ',len(stage1_genes),', spot box: ',grid,' px, frames: ',frames.shape,', device: ',device)


#####Stage 1
stage1_model_f=args.stage1_model if args.stage1_model else save_prefix+'_stage1_model.pt'
if first_step:
    object_labeled_mask,slot_index,detected_cell_mask=TrainStage1(train_x,train_y[:,stage1_genes],len(stage1_genes),device,stage1_model_f,save_prefix)
else:
    object_labeled_mask,slot_index,detected_cell_mask=utils.LoadIntermediate(save_prefix+'_intermediate.h5')


#####Stage 2
object_level_expressions_record_all=TrainStage2(train_y,frames,object_labeled_mask,slot_index,detected_cell_mask,num_genes,device,save_prefix)


#####Single-cell profile
if args.experiment_type=='sim':
    adata=utils.SaveSingleCells(save_prefix,object_level_expressions_record_all,object_labeled_mask,slot_index,gene_names,spot_ids,grid,n_rows,n_cols,image.shape[:2])
elif args.experiment_type=='visium':
    adata=utils.SaveVisiumCells(save_prefix,object_level_expressions_record_all,object_labeled_mask,slot_index,gene_names,spot_ids,visium)

print('Saved: ',save_prefix+'_cells.h5ad',', ',save_prefix+'_cell_mask.npy')

print('Done')
