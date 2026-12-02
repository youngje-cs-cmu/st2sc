#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 24 11:19:02 2024

@author: yjadvance
"""

import os
import json
import numpy as np
import h5py
import scipy
import scipy.sparse
import scipy.stats
import scipy.ndimage
import skimage
import skimage.transform
import torch
import pandas as pd
import anndata


def LoadData(data_path):
    data=h5py.File(data_path, "r")

    counts = scipy.sparse.csr_matrix(
        (
            data["counts"]["data"],
            data["counts"]["indices"],
            data["counts"]["indptr"],
        ),
        shape=(
            len(data["counts"]["index"]),
            len(data["counts"]["columns"]),
        ),
    )

    counts=counts.toarray()
    gene_names=[c.decode() if isinstance(c,bytes) else str(c) for c in data['counts']['columns'][()]]
    spot_ids=data['counts']['index'][()]
    image=data['image'][()]
    label=data['label'][()]
    data.close()
    return counts,gene_names,spot_ids,image,label


def LoadLayout(data_path):
    with h5py.File(data_path, "r") as data:
        if 'spot_size_px' not in data.attrs:
            return None
        return {'spot_size_px':int(data.attrs['spot_size_px']),'grid_rows':int(data.attrs['grid_rows']),'grid_cols':int(data.attrs['grid_cols']),
                'frame_margin_px':int(data.attrs['frame_margin_px']) if 'frame_margin_px' in data.attrs else None}


def SpotImages(image,grid,n_rows,n_cols,patch_size):
    img_whole_spot_level=[]
    for i in range(n_rows):
        for j in range(n_cols):
            coords=image[i*grid:(i+1)*grid,j*grid:(j+1)*grid,:]
            if grid!=patch_size:
                coords=skimage.transform.resize(coords,(patch_size,patch_size,3))
            img_whole_spot_level.append(coords)
    return np.asarray(img_whole_spot_level)


def LoadDataset(data_dir):
    data_path=os.path.join(data_dir,'generated_data.h5')
    counts,gene_names,spot_ids,image,label=LoadData(data_path)
    layout=LoadLayout(data_path)
    if layout is None and os.path.isfile(os.path.join(data_dir,'meta.json')):
        meta=json.load(open(os.path.join(data_dir,'meta.json')))
        layout={'spot_size_px':meta['box_px'],'grid_rows':meta['grid_rows'],'grid_cols':meta['grid_cols']}
    grid=layout['spot_size_px']
    n_rows,n_cols=layout['grid_rows'],layout['grid_cols']
    patch_size=grid
    train_x_spot=SpotImages(image,grid,n_rows,n_cols,patch_size)

    ###Case we want to use whole spot image
    train_x=torch.from_numpy(train_x_spot).float()
    train_y=torch.from_numpy(counts).float()
    train_x=train_x.permute(0,3,1,2)
    return train_x,train_y,image,gene_names,spot_ids,layout,grid,n_rows,n_cols,patch_size


def LoadFrames(data_dir,image,grid,n_rows,n_cols,box_margin):
    data_path=os.path.join(data_dir,'generated_data.h5')
    if os.path.isfile(data_path):
        with h5py.File(data_path, "r") as data:
            if 'frames' in data and data.attrs.get('frame_margin_px')==box_margin:
                frames=data['frames'][()]
                return frames.astype(np.float32)/255,data_path+':frames'
    frames_f=os.path.join(data_dir,'sim_test_box_ctx%d.npy'%(grid+2*box_margin))
    if os.path.isfile(frames_f):
        frames=np.load(frames_f)
        return frames.astype(np.float32)/255,frames_f


class CellBoundBatches(object):
    def __init__(self,n_cells_per_spot,max_spots=64,max_cells=1200,seed=0):
        self.n_cells_per_spot=np.asarray(n_cells_per_spot)
        self.max_spots=max_spots
        self.max_cells=max_cells
        self.rng=np.random.default_rng(seed)
    def __iter__(self):
        order=self.rng.permutation(len(self.n_cells_per_spot))
        cur=[]
        tot=0
        for b in order:
            n=self.n_cells_per_spot[b]
            if cur and (tot+n>self.max_cells or len(cur)>=self.max_spots):
                yield cur
                cur=[]
                tot=0
            cur.append(int(b))
            tot+=n
        if cur:
            yield cur
    def __len__(self):
        return int(np.ceil(len(self.n_cells_per_spot)/self.max_spots))


def ToDevice(model,device):
    device=torch.device(device)
    if device.type=='cuda':
        model=torch.nn.DataParallel(model,device_ids=[device.index if device.index is not None else 0])
    else:
        model=torch.nn.DataParallel(model)
        model.device_ids=[]
    model.to(device)
    return model


def GetProposals(model,train_loader):
    ###Attention gradient flow tracking on every spot: one label map per spot (0 background, k = object k), in batches as the loader gives them
    proposals=[]
    model.eval()
    with torch.no_grad():
        for idx, (x,y) in enumerate(train_loader):
            model_output,object_labels,attention_avg,guided_object_prev_filtering=model(x,status='step2',epoch_cur=0,batch_idx=idx)
            proposals.append(object_labels.detach().cpu())
            if idx%50==0:
                print(idx,' th idx completed in Getting the interesting points part')
    return proposals


def SaveIntermediate(save_path,object_labeled_mask,slot_index,size_filter,patch_size,grid,n_rows,n_cols,num_batch):
    with h5py.File(save_path,'w') as f:
        f.create_dataset('label_maps',data=object_labeled_mask.numpy().astype(np.int32),compression='gzip')
        f.create_dataset('slot_index',data=slot_index.numpy().astype(np.int64),compression='gzip')
        f.attrs['size_filter']=-1 if size_filter is None else size_filter
        f.attrs['patch_size']=patch_size
        f.attrs['grid']=grid
        f.attrs['n_rows']=n_rows
        f.attrs['n_cols']=n_cols
        f.attrs['num_batch']=num_batch


def LoadIntermediate(save_path):
    with h5py.File(save_path,'r') as f:
        object_labeled_mask=torch.from_numpy(f['label_maps'][()]).float()
        slot_index=torch.from_numpy(f['slot_index'][()]).long()
        size_filter=int(f.attrs['size_filter'])
    detected_cell_mask=(slot_index>=0).float()
    print('stage-1 proposals from: ',save_path,': ',int(detected_cell_mask.sum()),' in ',slot_index.size(0),' spots, made with size filter ',size_filter)
    return object_labeled_mask,slot_index,detected_cell_mask


def SaveSingleCells(save_prefix,object_level_expressions_record_all,object_labeled_mask,slot_index,gene_names,spot_ids,grid,n_rows,n_cols,image_shape):
    cell_mask=np.zeros(image_shape,dtype=np.int32)
    X=[]
    spot_index=[]
    stage1_label=[]
    slot=[]
    area_px=[]
    x_px=[]
    y_px=[]
    for i in range(slot_index.size(0)):
        row,col=i//n_cols,i%n_cols
        cur_image=object_labeled_mask[i].numpy()
        cur_cell_mask=cell_mask[row*grid:(row+1)*grid,col*grid:(col+1)*grid]
        for m in range(slot_index.size(1)):
            cur_label=int(slot_index[i,m])
            if cur_label<0:
                continue
            ys,xs=np.nonzero(cur_image==cur_label)
            X.append(object_level_expressions_record_all[i,m].numpy())
            spot_index.append(i)
            stage1_label.append(cur_label)
            slot.append(m)
            area_px.append(len(ys))
            x_px.append(col*grid+xs.mean())
            y_px.append(row*grid+ys.mean())
            cur_cell_mask[ys,xs]=len(X)

    X=np.asarray(X,dtype=np.float32).reshape(len(spot_index),len(gene_names))
    if np.array_equal(X,np.rint(X)):
        X=X.astype(np.int32)
    spot_index=np.asarray(spot_index,dtype=np.int64)
    obs=pd.DataFrame({'cell_id':np.arange(1,len(X)+1),'spot_index':spot_index,'spot_id':np.asarray(spot_ids)[spot_index],
                      'stage1_label':np.asarray(stage1_label,dtype=np.int64),'slot':np.asarray(slot,dtype=np.int64),'area_px':np.asarray(area_px,dtype=np.int64),
                      'x':np.asarray(x_px,dtype=np.float32),'y':np.asarray(y_px,dtype=np.float32)},index=['cell_%d'%(k+1) for k in range(len(X))])
    adata=anndata.AnnData(X=scipy.sparse.csr_matrix(X),obs=obs,var=pd.DataFrame(index=list(gene_names)))
    adata.obsm['spatial']=np.stack([obs['x'].to_numpy(),obs['y'].to_numpy()],axis=1)
    adata.uns['st2sc']={'X':'recovered single cells: the counts handed out to them; the cells of a spot sum to the counts of the spot',
                        'spatial':'x = column, y = row of the cell centroid, in pixels of the image of generated_data.h5',
                        'spot_index':'row of the spot in the counts matrix (0-based); spot_id is its id in generated_data.h5',
                        'cell_mask':os.path.basename(save_prefix)+'_cell_mask.npy: label image in pixels of the data image, 0 = no cell, k = the cell with cell_id k'}
    adata.write_h5ad(save_prefix+'_cells.h5ad',compression='gzip')
    np.save(save_prefix+'_cell_mask.npy',cell_mask)
    return adata




def ReadVisiumPositions(positions_f):
    columns=['barcode','in_tissue','array_row','array_col','pxl_row_in_fullres','pxl_col_in_fullres']
    with open(positions_f) as f:
        first=f.readline()
    if first.split(',')[0].strip().strip('"').lower()=='barcode':
        positions=pd.read_csv(positions_f)
        positions=positions.rename(columns={c:c.strip() for c in positions.columns})
    else:
        positions=pd.read_csv(positions_f,header=None,names=columns)
    return positions[columns]


def ReadVisiumCounts(counts_f):
    with h5py.File(counts_f,'r') as f:
        m=f['matrix']
        X=scipy.sparse.csc_matrix((m['data'][()],m['indices'][()],m['indptr'][()]),shape=tuple(m['shape'][()])).T.tocsr()
        gene_names=np.array([s.decode() if isinstance(s,bytes) else s for s in m['features/name'][()]])
        feature_type=np.array([s.decode() if isinstance(s,bytes) else s for s in m['features/feature_type'][()]])
        barcodes=np.array([s.decode() if isinstance(s,bytes) else s for s in m['barcodes'][()]])
    keep=feature_type=='Gene Expression'
    return X[:,keep],gene_names[keep],barcodes


def ReadImage(image_f):
    if os.path.splitext(image_f)[1].lower() in ('.tif','.tiff','.btf'):
        import tifffile
        with tifffile.TiffFile(image_f) as tf:
            image=tf.series[0].asarray()
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS=None
        image=np.asarray(Image.open(image_f))
    if image.ndim==2:
        image=np.stack([image]*3,axis=-1)
    if image.shape[0] in (3,4) and image.shape[-1] not in (3,4):
        image=np.moveaxis(image,0,-1)
    image=image[...,:3]
    if image.dtype==np.uint16:
        image=(image>>8).astype(np.uint8)
    elif image.dtype!=np.uint8:
        image=np.clip(image*(255.0 if image.max()<=1 else 1.0),0,255).astype(np.uint8)
    return image


def VisiumPitch(positions):
    left=positions[['array_row','array_col','pxl_row_in_fullres','pxl_col_in_fullres']]
    right=left.assign(array_col=left.array_col-2)
    pair=left.merge(right,on=['array_row','array_col'],suffixes=('','_next'))
    return float(np.hypot(pair.pxl_row_in_fullres-pair.pxl_row_in_fullres_next,pair.pxl_col_in_fullres-pair.pxl_col_in_fullres_next).mean())


def DetectRotation(image,positions):
    ###Only for an image file stored turned against the spot positions
    H,W=image.shape[:2]
    step=max(1,int(round(VisiumPitch(positions)/8)))
    small=image[:H//step*step,:W//step*step].reshape(H//step,step,W//step,step,3).mean((1,3))
    saturation=scipy.ndimage.uniform_filter(small.max(2)-small.min(2),3)
    rows=positions.pxl_row_in_fullres.values
    cols=positions.pxl_col_in_fullres.values
    tissue=positions.in_tissue.values==1
    scores=[]
    for k in range(4):
        cur=np.rot90(saturation,k)
        r=np.floor(rows/step).astype(int)
        c=np.floor(cols/step).astype(int)
        inside=(r>=0)&(c>=0)&(r<cur.shape[0])&(c<cur.shape[1])
        if not inside[tissue].all():
            scores.append(-1.0)
            continue
        value=cur[r[inside],c[inside]]
        t=tissue[inside]
        n_in,n_out=int(t.sum()),int((~t).sum())
        rank=scipy.stats.rankdata(value)
        scores.append(float((rank[t].sum()-n_in*(n_in+1)/2.0)/max(n_in*n_out,1)))
    return int(np.argmax(scores)),scores


def LoadVisium(image_f,counts_f,positions_f,scalefactors_f,patch_size,spot_um,box_margin=None,rotate_k=0,min_counts=0,n_spots=0):
    scale_factor=json.load(open(scalefactors_f))
    positions=ReadVisiumPositions(positions_f)
    X,gene_names,barcodes=ReadVisiumCounts(counts_f)

    image=ReadImage(image_f)
    raw_shape=image.shape
    rotation_scores=[]
    if rotate_k<0:
        rotate_k,rotation_scores=DetectRotation(image,positions)
    if rotate_k:
        image=np.rot90(image,rotate_k)
    H,W=image.shape[:2]
    print('Visium image: ',image_f,raw_shape,', np.rot90 k = ',rotate_k,', in-tissue against other positions by turn: ',[round(s,3) for s in rotation_scores])

    spot_px=scale_factor['spot_diameter_fullres']
    um_per_px=spot_um/spot_px
    pitch_px=VisiumPitch(positions)
    patch_um=spot_um
    if box_margin is None:
        box_margin=int(round((pitch_px-spot_px)/2*patch_size/spot_px))
    print('Visium scale: spot ',round(spot_px,3),' px = ',spot_um,' um, so ',round(um_per_px,5),' um/px; spot pitch ',round(pitch_px,2),' px = ',round(pitch_px*um_per_px,2),' um')

    sel=positions[positions.in_tissue==1]
    order={b:i for i,b in enumerate(barcodes)}
    sel=sel[sel.barcode.isin(order)].copy()
    sel['expr_row']=sel.barcode.map(order)
    sel['n_counts']=np.asarray(X[sel.expr_row.values].sum(1)).ravel()
    if min_counts:
        sel=sel[sel.n_counts>=min_counts]

    patch_px=int(round(patch_um/um_per_px))
    half=patch_um/um_per_px/2.0
    boxes=[]
    spot_affine=[]
    keep=[]
    for _,s in sel.iterrows():
        a=int(round(s.pxl_col_in_fullres-half))
        b=int(round(s.pxl_row_in_fullres-half))
        c=a+int(round(2*half))
        d=b+int(round(2*half))
        if a<0 or b<0 or c>W or d>H:
            keep.append(False)
            continue
        box=image[b:d,a:c,:3]
        sc=patch_px/float(c-a)
        spot_affine.append(np.array([[sc/um_per_px,0.0,-a*sc],[0.0,sc/um_per_px,-b*sc]]))
        boxes.append(box)
        keep.append(True)
    keep=np.array(keep,bool)
    if not keep.all():
        print('dropped ',int((~keep).sum()),' spots whose ',patch_um,' um box falls outside the image')
    sel=sel[keep].reset_index(drop=True)
    if n_spots:
        sel=sel.iloc[:n_spots]
        boxes=boxes[:n_spots]
        spot_affine=spot_affine[:n_spots]
    boxes=np.asarray(boxes,np.uint8)
    spot_affine=np.asarray(spot_affine,np.float64)
    counts=np.asarray(X[sel.expr_row.values].todense(),dtype=np.float32)

    if patch_size==patch_px:
        crops=boxes.astype(np.float32)
    else:
        crops=np.stack([skimage.transform.resize(box,(patch_size,patch_size,3),order=3,anti_aliasing=True,preserve_range=True) for box in boxes]).astype(np.float32)
    crops*=1.0/255.0

    crop_size=patch_size+2*box_margin
    crop_um=crop_size*(patch_um/patch_size)
    crop_px=int(round(crop_um/um_per_px))
    centre=np.column_stack([sel.pxl_row_in_fullres.values,sel.pxl_col_in_fullres.values]).astype(int)
    half_px=crop_px//2
    frames=np.empty((len(sel),crop_size,crop_size,3),np.float32)
    for i in range(len(sel)):
        r0,c0=centre[i,0]-half_px,centre[i,1]-half_px
        buf=np.full((crop_px,crop_px,3),255,np.uint8)
        rs,re=max(r0,0),min(r0+crop_px,H)
        cs,ce=max(c0,0),min(c0+crop_px,W)
        if re>rs and ce>cs:
            buf[rs-r0:re-r0,cs-c0:ce-c0]=image[rs:re,cs:ce,:3]
        frames[i]=skimage.transform.resize(buf,(crop_size,crop_size,3),order=3,anti_aliasing=True,preserve_range=True)*(1.0/255.0)

    yy,xx=np.mgrid[0:patch_px,0:patch_px]+0.5
    spot_mask=((yy-patch_px/2)**2+(xx-patch_px/2)**2)<=(spot_um/patch_um*patch_px/2)**2
    spot_mask=skimage.transform.resize(spot_mask.astype(np.float32),(patch_size,patch_size),order=0,anti_aliasing=False,preserve_range=True)>0.5

    visium={'spots':sel.drop(columns=['expr_row']).reset_index(drop=True),'spot_affine':spot_affine,'spot_mask':spot_mask,
            'patch_px':patch_px,'patch_size':patch_size,'patch_um':patch_um,'spot_um':spot_um,'box_margin':box_margin,'um_per_px':um_per_px,'pitch_um':pitch_px*um_per_px,
            'rotate_k':int(rotate_k),'rotation_scores':rotation_scores,'image_shape':[H,W],'scale_factor':scale_factor}
    print('Visium spots: ',len(sel),' of ',int((positions.in_tissue==1).sum()),' in the tissue, genes: ',counts.shape[1],', box ',patch_um,' um = ',patch_px,' px -> ',patch_size,' px (',round(patch_um/patch_size,3),' um/px), frame ',crop_size,' px = ',round(crop_um,1),' um')
    print('Visium counts: per spot median ',float(np.median(counts.sum(1))),', detected genes per spot median ',float(np.median((counts>0).sum(1))),', integer: ',bool(np.allclose(counts,np.round(counts))))

    train_x=torch.from_numpy(crops).float()
    train_x=train_x.permute(0,3,1,2)
    train_y=torch.from_numpy(counts).float()
    return train_x,train_y,frames,gene_names,sel.barcode.values.astype(str),visium


def PatchToFullres(patch_yx,affine,patch_px,patch_size,um_per_px):
    patch_yx=np.asarray(patch_yx,np.float64)
    affine=np.asarray(affine,np.float64)
    s=float(patch_px)/float(patch_size)
    native_yx=(patch_yx+0.5)*s-0.5
    native_xy=native_yx[:,::-1]
    M=affine[:,:,:2]
    t=affine[:,:,2]
    um_xy=np.einsum('kij,kj->ki',np.linalg.inv(M),native_xy-t)
    px_xy=um_xy/um_per_px
    return px_xy[:,::-1]


def HighlyVariable(counts,n_top):
    size=np.maximum(counts.sum(1,keepdims=True),1.0)
    return np.argsort(-np.log1p(counts/size*1e4).var(0))[:n_top]


def SaveVisiumCells(save_prefix,object_level_expressions_record_all,object_labeled_mask,slot_index,gene_names,spot_ids,visium):
    cell_mask=np.zeros(tuple(object_labeled_mask.shape),dtype=np.int32)
    X=[]
    spot_index=[]
    stage1_label=[]
    slot=[]
    area_px=[]
    patch_yx=[]
    for i in range(slot_index.size(0)):
        cur_image=object_labeled_mask[i].numpy()
        for m in range(slot_index.size(1)):
            cur_label=int(slot_index[i,m])
            if cur_label<0:
                continue
            ys,xs=np.nonzero(cur_image==cur_label)
            X.append(object_level_expressions_record_all[i,m].numpy())
            spot_index.append(i)
            stage1_label.append(cur_label)
            slot.append(m)
            area_px.append(len(ys))
            patch_yx.append((ys.mean(),xs.mean()))
            cell_mask[i,ys,xs]=len(X)

    X=np.asarray(X,dtype=np.float32).reshape(len(spot_index),len(gene_names))
    if np.array_equal(X,np.rint(X)):
        X=X.astype(np.int32)
    spot_index=np.asarray(spot_index,dtype=np.int64)
    image_yx=PatchToFullres(np.asarray(patch_yx).reshape(-1,2),visium['spot_affine'][spot_index],visium['patch_px'],visium['patch_size'],visium['um_per_px'])
    obs=pd.DataFrame({'cell_id':np.arange(1,len(X)+1),'spot_index':spot_index,'spot_id':np.asarray(spot_ids)[spot_index],
                      'stage1_label':np.asarray(stage1_label,dtype=np.int64),'slot':np.asarray(slot,dtype=np.int64),'area_px':np.asarray(area_px,dtype=np.int64),
                      'x':image_yx[:,1].astype(np.float32),'y':image_yx[:,0].astype(np.float32)},index=['cell_%d'%(k+1) for k in range(len(X))])
    adata=anndata.AnnData(X=scipy.sparse.csr_matrix(X),obs=obs,var=pd.DataFrame(index=list(gene_names)))
    adata.obsm['spatial']=np.stack([obs['x'].to_numpy(),obs['y'].to_numpy()],axis=1)
    adata.uns['st2sc']={'X':'recovered single cells: the counts handed out to them; the cells of a spot sum to the counts of the spot',
                        'spatial':'x = column, y = row of the cell centroid, in pixels of the full-resolution image',
                        'spot_index':'row of the spot in the data (0-based); spot_id is its barcode',
                        'cell_mask':os.path.basename(save_prefix)+'_cell_mask.npy: one label image per spot (spots x patch_size x patch_size), 0 = no cell, k = the cell with cell_id k',
                        'spot_box':'spot_box_x0 / spot_box_y0 = the corner of every spot box in pixels of the full-resolution image, spot_box_px = its side'}
    adata.uns['spot_box_x0']=-visium['spot_affine'][:,0,2]
    adata.uns['spot_box_y0']=-visium['spot_affine'][:,1,2]
    adata.uns['spot_box_px']=visium['patch_px']
    adata.write_h5ad(save_prefix+'_cells.h5ad',compression='gzip')
    np.save(save_prefix+'_cell_mask.npy',cell_mask)
    return adata
