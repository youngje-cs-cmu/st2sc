import numpy as np
from tqdm import tqdm, trange
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
import skimage
import skimage.morphology as mp
from skimage import measure as ms
from torchvision.ops import masks_to_boxes
import copy

from torchvision.transforms import ToTensor, GaussianBlur
import matplotlib.pyplot as plt
import os
import matplotlib.patches as patches
from skimage.feature import blob_dog, blob_log, blob_doh
import scipy
from skimage.segmentation import watershed

class PatchEmbedding(nn.Module):
    def __init__(self,image_size,patch_size,hidden_size):
        super(PatchEmbedding,self).__init__()
        if len(image_size)==4:
            n,c,h,w = image_size
        elif len(image_size)==5:
            n,c,h,w= image_size[0],image_size[2],image_size[3],image_size[4]

        self.n_patches = h // patch_size
        self.projection = nn.Conv2d(c,hidden_size,kernel_size=self.n_patches,stride=self.n_patches)

    def forward(self,x):
        x = self.projection(x)
        x = x.flatten(2).transpose(1,2)
        return x

def get_positional_embeddings(sequence_length,d):
    result = torch.ones(sequence_length, d)
    for i in range(sequence_length):
        for j in range(d):
            result[i][j] = np.sin(i/10000**(j/d)) if j%2 ==0 else np.cos(i/10000**((j-1)/d))
    return result

def DebugImage(target,name,batch_idx,epoch_cur,debug_info,mode='bilinear',size=(100,100)):
    if not debug_info:
        return
    if isinstance(target,np.ndarray):
        target=torch.from_numpy(target)
    target=target.detach().cpu()
    if not torch.is_floating_point(target):
        target=target.float()
    if target.dim()==2:
        target=torch.unsqueeze(target, 0)
    elif target.size(0) not in [1,3] and target.size(2) in [1,3]:
        target=target.permute((2,0,1))
    target=torch.unsqueeze(target, 0)
    if size is not None:
        if mode=='bilinear':
            target=F.interpolate(target,size=size,mode=mode,align_corners=False)
        else:
            target=F.interpolate(target,size=size,mode=mode)
    target=target.squeeze(0)
    if target.size(0)==1:
        target=target.squeeze(0).clone().numpy()
    else:
        target=target.permute((1,2,0)).numpy()
        if target.max()>1:
            target=np.asarray(target,dtype=np.uint8)
        else:
            target=np.clip(target,0,1)
    os.makedirs(os.path.join(debug_info,'attention_sum'),exist_ok=True)
    plt.imsave(os.path.join(debug_info,'attention_sum',name+str(batch_idx)+'_epoch_'+str(epoch_cur)+'.jpg'),target)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self,d,n_heads=2):
        super(MultiHeadSelfAttention,self).__init__()
        self.d = d
        self.n_heads = n_heads

        assert d % n_heads ==0

        d_head = int(d/n_heads)

        self.q_mappings = nn.ModuleList([nn.Linear(d_head,d_head) for _ in range(self.n_heads)])
        self.k_mappings = nn.ModuleList([nn.Linear(d_head,d_head) for _ in range(self.n_heads)])
        self.v_mappings = nn.ModuleList([nn.Linear(d_head,d_head) for _ in range(self.n_heads)])
        self.d_head = d_head
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, sequences,guided_attention=None):

        result = []
        attention_all = []
        for idx,sequence in enumerate(sequences):
            seq_result = []
            attention_cur=[]
            for head in range(self.n_heads):
                q_mapping = self.q_mappings[head]
                k_mapping = self.k_mappings[head]
                v_mapping = self.v_mappings[head]

                seq = sequence[:,head*self.d_head:(head+1)*self.d_head]
                q,k,v = q_mapping(seq), k_mapping(seq), v_mapping(seq)

                if guided_attention==None:
                    attention = self.softmax(q@k.T / (self.d_head**0.5))
                else:
                    attention = self.softmax(q@k.T / (self.d_head**0.5))
                    attention_temp=attention.clone()
                    guided_attention_cur=guided_attention[idx]
                    guided_attention_cur=guided_attention_cur.flatten().unsqueeze(1)
                    guided_attention_cur=guided_attention_cur.repeat(1,attention.size(1))
                    guided_attention_cur=guided_attention_cur.permute((1,0))
                    attention_vision_part_normalized=torch.sum(attention[:,attention.size(0)-guided_attention_cur.size(1):],dim=1)

                    attention_vision_part_normalized=torch.div(attention_vision_part_normalized,torch.sum(guided_attention_cur,dim=1)).reshape(-1,1).repeat(1,guided_attention_cur.size(1))
                    guided_attention_cur=guided_attention_cur*attention_vision_part_normalized

                    attention_temp[:,attention.size(0)-guided_attention_cur.size(1):]=guided_attention_cur
                    attention=attention_temp

                attention_cur.append(attention)
                seq_result.append(attention @ v)
            result.append(torch.hstack(seq_result))

            attention_all.append(torch.stack(attention_cur))

        return torch.cat([torch.unsqueeze(r, dim=0) for r in result]), torch.cat([torch.unsqueeze(a, dim=0) for a in attention_all])

class ViTBlock(nn.Module):
    def __init__(self, hidden_d, n_heads, mlp_ratio = 4):
        super(ViTBlock, self).__init__()
        self.hidden_d = hidden_d
        self.n_heads = n_heads

        self.norm1 = nn.LayerNorm(hidden_d)
        self.mhsa = MultiHeadSelfAttention(hidden_d,n_heads)

        self.norm2 = nn.LayerNorm(hidden_d)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_d, mlp_ratio*hidden_d),
            nn.GELU(),
            nn.Linear(mlp_ratio*hidden_d, hidden_d)
            )

    def forward(self, x,guided_attention=None):
        if guided_attention==None:
            out, attention =self.mhsa(self.norm1(x))
        else:
            out, attention =self.mhsa(self.norm1(x),guided_attention)
        out = x+ out
        out = out+self.mlp(self.norm2(out))
        return out, attention

class VGT(nn.Module):
    def __init__(self,nchw=(1,1,28,28),patch_size=7,n_batches=10, n_blocks = 2, hidden_d = 8, n_heads =2,n_genes=117, out_d=10,device='cpu',threshold=0,return_attention=True,debug_info=False,h_maxima=0.05,avg_pool_on=False):
        super(VGT,self).__init__()
        self.nchw =nchw
        self.n_patches = (nchw[2]/patch_size, nchw[3]/patch_size)

        self.hidden_d = hidden_d
        self.patch_size=patch_size
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.n_genes = n_genes
        self.device=device
        self.return_attention = return_attention
        self.debug_info = debug_info
        self.input_d = int(nchw[1]*self.n_patches[0] * self.n_patches[1])
        self.patchify = PatchEmbedding(self.nchw,patch_size,hidden_d)

        self.threshold = threshold
        self.h_maxima = h_maxima
        self.avg_pool_on = avg_pool_on

        self.class_token = nn.Parameter(torch.rand(self.n_genes,self.hidden_d))

        self.pos_embed = nn.Parameter(torch.rand(1,15+self.n_genes, self.hidden_d))

        self.blocks = nn.ModuleList([ViTBlock(hidden_d, n_heads) for _ in range(n_blocks)])

        self.gene_expression_many_to_one=nn.Sequential(
            nn.Linear(self.hidden_d,1),

            )
        self.summation = nn.Linear(15,1)
        self.gene_expression_many_to_one1=nn.Sequential(

            nn.Linear(self.hidden_d,self.n_genes),
            nn.ReLU(),

            )

        self.RegressionSolver=nn.Bilinear(in1_features=self.hidden_d,in2_features=self.hidden_d,out_features=self.n_genes)

        self.avg_pool = nn.AvgPool2d((3,3), stride=1,padding=1)

    def RoundFloat(self,x):
        if x>=0:
            t = torch.ceil(x)
            if t-x>0.5:
                t -=1.0
            return t
        else:
            t = torch.ceil(-x)
            if t+x > 0.5:
                t -=1.0
            return -t

    def DetectCycle(self,trajectory, points,z):

        length = 0

        xMin = torch.min(torch.from_numpy(trajectory[int(z),0:points,0]))
        xMax = torch.max(torch.from_numpy(trajectory[int(z),0:points,0]))

        xRange = xMax - xMin +1

        yMin = torch.min(torch.from_numpy(trajectory[int(z),0:points,1]))
        yMax = torch.max(torch.from_numpy(trajectory[int(z),0:points,1]))

        yRange = yMax - yMin +1

        trajectory_map = torch.zeros(int(xRange),int(yRange))
        for i in range(points):
            if trajectory_map[int(trajectory[int(z),i,0]-xMin), int(trajectory[int(z),i,1]-yMin)] ==1:
                break
            else:
                trajectory_map[int(trajectory[int(z),i,0]-xMin), int(trajectory[int(z),i,1]-yMin)] = 1
            length +=1

        return length

    def CompactLabels(self,lab):

        ids = torch.unique(lab)
        ids = ids[ids>0]
        remap = torch.zeros(int(lab.max())+1,dtype=torch.int64)
        remap[ids] = torch.arange(1,len(ids)+1)
        return remap[lab], len(ids)
    def BasinPeaks(self,lab,field,n):

        flat = lab.reshape(-1)
        fv = field.reshape(-1)
        peak = torch.full((n+1,),-float('inf')).scatter_reduce_(0,flat,fv,reduce='amax')
        is_peak = (fv>=peak[flat])&(flat>0)
        argpeak = torch.zeros(n+1,dtype=torch.int64)
        argpeak[flat[is_peak]] = torch.nonzero(is_peak).squeeze(1)
        return peak, argpeak
    def MergeByHMaxima(self,lab,field,h,max_iters=20):

        H, W = lab.shape
        for _ in range(max_iters):
            lab, n = self.CompactLabels(lab)
            if n == 0:
                break
            peak, _ = self.BasinPeaks(lab,field,n)
            keys, vals = [], []
            for a, b in ((0,1),(1,0),(1,1),(1,-1)):
                if b >= 0:
                    la, lb, fa, fb = lab[:H-a,:W-b], lab[a:,b:], field[:H-a,:W-b], field[a:,b:]
                else:
                    la, lb, fa, fb = lab[:H-a,-b:], lab[a:,:W+b], field[:H-a,-b:], field[a:,:W+b]
                m = (la!=lb)&(la>0)&(lb>0)
                x, y = la[m], lb[m]
                keys.append(torch.minimum(x,y)*(n+1)+torch.maximum(x,y))
                vals.append(torch.minimum(fa[m],fb[m]))
            keys, vals = torch.cat(keys), torch.cat(vals)
            if keys.numel() == 0:
                break
            uk, inv = torch.unique(keys,return_inverse=True)
            sad = torch.full((len(uk),),-float('inf')).scatter_reduce_(0,inv,vals,reduce='amax')
            lo, hi = uk//(n+1), uk%(n+1)
            best = torch.full((n+1,),-float('inf'))
            partner = torch.zeros(n+1,dtype=torch.int64)
            for s_, d_ in ((lo,hi),(hi,lo)):
                up = peak[d_]>peak[s_]
                best.scatter_reduce_(0,s_[up],sad[up],reduce='amax')
            for s_, d_ in ((lo,hi),(hi,lo)):
                up = (peak[d_]>peak[s_])&(sad>=best[s_])
                partner[s_[up]] = d_[up]
            rise = peak-best
            merge = (partner>0)&(rise<h)
            merge[0] = False

            flat = lab.reshape(-1)
            pad = torch.full((H+2,W+2),-1,dtype=lab.dtype)
            pad[1:-1,1:-1] = lab
            part_of_px = partner[lab]
            adj = torch.zeros_like(lab,dtype=torch.bool)
            for a, b in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
                adj |= (pad[1+a:H+1+a,1+b:W+1+b]==part_of_px)&(part_of_px>0)
            is_top = ((field>=peak[lab])&(lab>0)).reshape(-1)
            all_top_adj = torch.ones(n+1,dtype=torch.int64).scatter_reduce_(0,flat[is_top],adj.reshape(-1)[is_top].long(),reduce='amin')
            merge &= ~((rise==0)&(all_top_adj==0))
            if not merge.any():
                break
            parent = torch.arange(n+1)
            parent[merge] = partner[merge]
            for _ in range(32):
                p2 = parent[parent]
                if torch.equal(p2,parent):
                    break
                parent = p2
            lab = parent[lab]
        return self.CompactLabels(lab)
    def first_nonzero_pos(self,x):
        s = f"{x:.16f}".split('.')[1]
        for i, ch in enumerate(s, 1):
            if ch != '0':
                return i
        return 0

    def floats_below_digit(self,nums):

        positions = [self.first_nonzero_pos(x) for x in nums]
        min_pos = min(p for p in positions if p > 0)
        below_idx = [i for i, p in enumerate(positions) if p > min_pos]
        return min_pos, below_idx

    def AttentionGradientFlowTracking(self,attention, bin_size,threshold, K=50,epoch_cur=None,batch_idx=None,images=None):

        attention = attention.detach().cpu()
        factor=1
        num_batch=attention.size(1)

        attention=attention[:,:,:,:,self.n_genes:]
        attention=attention.reshape(attention.shape[0],attention.shape[1],attention.shape[2],attention.shape[3],self.patch_size,self.patch_size)
        width,height = attention.shape[4],attention.shape[5]

        attention_merged=torch.mean(attention,dim=[0,2,3])
        if self.avg_pool_on:
            attention_merged=self.avg_pool(attention_merged)

        attention_merged=attention_merged*(attention_merged[0].numel()/torch.sum(attention_merged,dim=[1,2],keepdim=True))
        grad_x,grad_y=torch.gradient(attention_merged,dim=[1,2])

        magnitude = torch.sqrt((grad_x**2+grad_y**2)+torch.finfo(float).eps)
        grad_x = grad_x/magnitude
        grad_y = grad_y/magnitude

        mapped = torch.zeros(attention_merged.shape)
        segmentation = torch.zeros(attention_merged.shape)

        sinks=[[] for _ in range(num_batch)]

        n,i,j=[],[],[]

        for idx in range(len(magnitude)):
            x_cur,y_cur = torch.meshgrid(torch.arange(magnitude[idx].size(0)),torch.arange(magnitude[idx].size(1)))
            attention_sum_flatten=magnitude[idx].flatten()
            x_cur=x_cur.flatten()
            y_cur=y_cur.flatten()
            attention_sum_order_index=torch.argsort(attention_sum_flatten,descending=False)
            x_cur=x_cur[attention_sum_order_index]*factor
            y_cur=y_cur[attention_sum_order_index]*factor
            n+=idx*torch.ones(len(x_cur))
            i+=x_cur
            j+=y_cur

        last_batch=-1

        cosphi_map = np.zeros(attention_merged.shape)
        cosphi_map_novel = np.zeros(attention_merged.shape)
        cosphi_map_both_neg = np.zeros(attention_merged.shape)
        strength_map_x = np.zeros(attention_merged.shape)
        strength_map_y = np.zeros(attention_merged.shape)
        for index, (z,x,y) in enumerate(zip(n,i,j)):

            cosphi = 1
            points = 1
            novel = 1

            if last_batch !=z:
                alloc = 1
            last_batch=z
            is_increasing=1

            trajectory = np.zeros((num_batch,K,2))
            trajectory[int(z),0,0] = int(x)
            trajectory[int(z),0,1] = int(y)
            last_xstep = 0
            last_ystep = 0

            while (cosphi >0):

                xStep = self.RoundFloat(grad_x[int(z),int(trajectory[int(z),points-1,0]), int(trajectory[int(z),points-1,1])])*bin_size
                yStep = self.RoundFloat(grad_y[int(z),int(trajectory[int(z),points-1,0]), int(trajectory[int(z),points-1,1])])*bin_size

                strength_map_x[int(z), int(trajectory[int(z),points-1, 0]), int(trajectory[int(z),points-1, 1])]=grad_x[int(z),int(trajectory[int(z),points-1,0]), int(trajectory[int(z),points-1,1])]
                strength_map_y[int(z), int(trajectory[int(z),points-1, 0]), int(trajectory[int(z),points-1, 1])]=grad_y[int(z),int(trajectory[int(z),points-1,0]), int(trajectory[int(z),points-1,1])]

                if grad_y[int(z),int(trajectory[int(z),points-1,0]), int(trajectory[int(z),points-1,1])] <0:
                    pass

                if xStep ==0 and yStep ==0 and last_xstep==0 and last_ystep==0:
                    novel = -1
                    break
                elif xStep ==0 and yStep ==0:
                    xStep = last_xstep
                    yStep = last_ystep

                last_xstep = xStep
                last_ystep = yStep

                if (trajectory[int(z),points-1,0]+xStep<0) or (trajectory[int(z),points-1,0]+xStep>width-1) or (trajectory[int(z),points-1,1]+yStep<0) or (trajectory[int(z),points-1,1]+yStep>height-1):
                    break

                if points < K:
                    trajectory[int(z),points,0] = trajectory[int(z),points-1, 0] + xStep
                    trajectory[int(z),points,1] = trajectory[int(z),points-1, 1] + yStep

                else:

                    cycle = self.DetectCycle(trajectory,points,int(z))

                    if cycle == points:

                        temp = trajectory
                        trajectory = np.zeros((len(temp),2*temp.shape[1],2))
                        print('K: ',K)
                        print('alloc: ',alloc)
                        print('temp: ',np.shape(temp))
                        print('trajectory: ',np.shape(trajectory))
                        trajectory[:,:temp.shape[1], ] = temp
                        alloc +=1

                        trajectory[int(z),points, 0] = trajectory[int(z),points-1, 0] +xStep
                        trajectory[int(z),points, 1] = trajectory[int(z),points-1, 1] +yStep
                    else:
                        points = cycle

                        break

                if mapped[int(z), int(trajectory[int(z),points, 0]), int(trajectory[int(z),points, 1])] >0:
                    novel = 0
                    cosphi = -1
                    cosphi_map[int(z), int(trajectory[int(z),points-1, 0]), int(trajectory[int(z),points-1, 1])]=cosphi

                else:
                    cosphi = grad_y[int(z),int(trajectory[int(z),points-1, 0]),int(trajectory[int(z),points-1, 1])]*grad_y[int(z),int(trajectory[int(z),points, 0]),int(trajectory[int(z),points, 1])] +grad_x[int(z),int(trajectory[int(z),points-1, 0]),int(trajectory[int(z),points-1, 1])]*grad_x[int(z),int(trajectory[int(z),points, 0]),int(trajectory[int(z),points, 1])]
                    cosphi_map[int(z), int(trajectory[int(z),points-1, 0]), int(trajectory[int(z),points-1, 1])]=cosphi

                points +=1

            if novel ==1:

                sinks[int(z)].append(trajectory[int(z),points-1,])
                mapped[int(z), int(trajectory[int(z),points-1,0]),int(trajectory[int(z),points-1,1])] = len(sinks[int(z)])

                for j in range(points):
                    segmentation[int(z),int(trajectory[int(z),j,0]),int(trajectory[int(z),j,1])] = len(sinks[int(z)])

            elif novel ==0:

                for j in range(points):
                    segmentation[int(z),int(trajectory[int(z),j,0]),int(trajectory[int(z),j,1])] = segmentation[int(z),int(trajectory[int(z),points-1,0]),int(trajectory[int(z),points-1,1])]

        def SelectStrongSinks(sinks,mapped,segmentation_dict,num_batch,threshold,guided_object_from_prev=None,dilated_from_prev=None,computed_cosphi_map=None):

            sinks_new=[[] for _ in range(num_batch)]
            mapped_new=torch.zeros(mapped.shape)

            segmentation_dict_direction =  [dict([]) for _ in range(num_batch)]
            for i in range(num_batch):
                for j in range(len(sinks[i])):
                    key=int(mapped[i][int(sinks[i][j][0]),int(sinks[i][j][1])])
                    direction=np.zeros((3,3))
                    for k in range(len(segmentation_dict[i][key])):

                        if len(segmentation_dict[i][key][k][0])==1:
                            continue

                        point_cur=np.asarray(segmentation_dict[i][key][k][0][-1])
                        direction_cur=np.asarray(segmentation_dict[i][key][k][0][-2])
                        direction_cur=direction_cur-point_cur
                        direction[1+direction_cur[0],1+direction_cur[1]]=1
                    segmentation_dict_direction[i][key]=np.sum(direction)
                    if np.sum(direction)>threshold:
                        sinks_new[i].append(sinks[i][j])
                        mapped_new[i][int(sinks[i][j][0]),int(sinks[i][j][1])]=key

            seedImage = np.zeros(segmentation.shape)
            erosion = np.zeros(segmentation.shape)
            dilated = np.zeros(segmentation.shape)

            guided_object=torch.zeros(segmentation.size())
            labels = []
            for i in range(len(sinks_new)):
                cur_neg_cosphi_map = computed_cosphi_map[i]<=0
                for j in range(len(sinks_new[i])):
                    seedImage[i][int(sinks_new[i][j][0]),int(sinks_new[i][j][1])] = j+1

                labeled,num_objects=scipy.ndimage.label(1*(seedImage[i]>0),structure=np.ones((3,3)))

                dilated[i] = mp.dilation(labeled,footprint=np.ones((3,3)))
                labels.append(num_objects)

                outer_val = dilated[i][1,1]
                vals = np.unique(dilated[i])
                for val in vals:
                    cur_label_image = dilated[i] == val
                    cur_label_image  = np.nonzero(cur_label_image)
                    y_min,y_max = cur_label_image[0].min(),cur_label_image[0].max()
                    x_min,x_max = cur_label_image[1].min(),cur_label_image[1].max()

                test_map=np.zeros((len(sinks_new[0]),seedImage.shape[1],seedImage.shape[2]))
                for j in range(len(sinks_new[i])):
                    key=int(mapped[i][int(sinks_new[i][j][0]),int(sinks_new[i][j][1])])
                    for trajectory in segmentation_dict[i][key]:

                        trajectory_map_single=np.zeros((seedImage.shape[1],seedImage.shape[2]))
                        for paths in trajectory:
                            for path in paths:
                                if isinstance(dilated_from_prev,np.ndarray):
                                    guided_object[i][path[0],path[1]]=dilated_from_prev[i][int(sinks_new[i][j][0]),int(sinks_new[i][j][1])]
                                    trajectory_map_single[path[0],path[1]]=1

                                else:
                                    guided_object[i][path[0],path[1]]=dilated[i][int(sinks_new[i][j][0]),int(sinks_new[i][j][1])]

            return guided_object,seedImage,labels,dilated
        def SelectSinksHMaxima(sinks,mapped,segmentation,attention_merged,num_batch,h_maxima):

            seedImage = np.zeros(segmentation.shape)
            guided_object=torch.zeros(segmentation.size())
            labels = []
            for i in range(num_batch):
                sink_pixels = mapped[i].numpy()>0
                seg = segmentation[i].numpy().astype(np.int64)
                grouped,num_groups = scipy.ndimage.label(sink_pixels,structure=np.ones((3,3)))
                group_of_sink = np.zeros(int(seg.max())+1,dtype=np.int64)
                group_of_sink[seg[sink_pixels]] = grouped[sink_pixels]
                lab = torch.from_numpy(group_of_sink[seg])
                field = attention_merged[i].detach().float()
                lab_merged,num_objects = self.MergeByHMaxima(lab.clone(),field,h_maxima*float(field.max()))
                if num_objects>0:

                    peak,argpeak = self.BasinPeaks(lab_merged,field,num_objects)
                    own = lab.reshape(-1)[argpeak[1:]]
                    keep = torch.zeros(int(lab.max())+1,dtype=torch.int64)
                    keep[own] = torch.arange(1,num_objects+1)
                    guided_object[i] = keep[lab].float()
                    for j in range(num_objects):
                        seedImage[i][int(argpeak[j+1])//seg.shape[1],int(argpeak[j+1])%seg.shape[1]] = j+1
                labels.append(num_objects)
            return guided_object,seedImage,labels
        guided_object,seedImage,labels=SelectSinksHMaxima(sinks,mapped,segmentation,attention_merged,num_batch,self.h_maxima)
        guided_object1,seedImage1,labels1=guided_object,seedImage,labels

        if self.debug_info:
            if batch_idx in [0,1,2,3,4,5,6,7,8,9,10]:
                DebugImage(attention_merged[0],'attention_sum_batch',batch_idx,epoch_cur,self.debug_info)
                DebugImage(torch.from_numpy(seedImage[0]),'sink_strong_batch',batch_idx,epoch_cur,self.debug_info,mode='nearest')
                DebugImage(guided_object[0],'GuidedObject_batch',batch_idx,epoch_cur,self.debug_info,mode='nearest')

        return guided_object1,labels,attention_merged, guided_object

    def forward(self, images,status,guided_attention=None,num_labels=None,epoch_cur=-1,batch_idx=None):
        if self.debug_info:
            if batch_idx in [0,1,2,3,4,5,6,7,8,9,10] and epoch_cur==0:
                DebugImage(images[0],'patch_img_batch',batch_idx,epoch_cur,self.debug_info,size=None)

        if status=='step1' or status=='step2':
            tokens= self.patchify(images)

            out = torch.stack([torch.vstack((self.class_token,tokens[i])) for i in range(len(tokens))])

            attention_all=[]

            for block in self.blocks:
                out,attention = block(out)
                if self.return_attention:
                    attention_all.append(attention)

            out1 = self.gene_expression_many_to_one(out[:,:self.n_genes])
            out1=out1.squeeze()

            if status=='step1':
                return out1,None

            attention_all = torch.stack(attention_all)

            object_labeled_mask,labels,attention_avg,guided_object_prev_filtering=self.AttentionGradientFlowTracking(attention_all,bin_size=1,threshold=self.threshold,epoch_cur=epoch_cur,batch_idx=batch_idx,images=images)

            return out1,object_labeled_mask,attention_avg,guided_object_prev_filtering

            if status=='step3':
                out= out.sum(dim=1)
            return out

def ProposalSlots(object_labeled_mask,size_filter=10,max_num_cells=None):

    cell_to_index = []
    for i in range(object_labeled_mask.shape[0]):
        cur_image = object_labeled_mask[i]
        cell_to_index_dict = {}
        cell_to_index_key = 0
        num_labels_all = torch.unique(cur_image)
        num_labels_all = num_labels_all[num_labels_all!=0]
        for cur_label in num_labels_all:
            cur_label_image = (cur_image==cur_label)
            if size_filter is not None and torch.sum(cur_label_image)<size_filter:
                continue
            cell_to_index_dict[float(cur_label)] = cell_to_index_key
            cell_to_index_key += 1
        cell_to_index.append(cell_to_index_dict)
    if max_num_cells is None:
        max_num_cells = max(len(d) for d in cell_to_index)
    slot_index = torch.full((len(cell_to_index),max_num_cells),-1,dtype=torch.long)
    for i,d in enumerate(cell_to_index):
        for cur_label,m in d.items():
            slot_index[i,m] = int(cur_label)
    cur_detected_cell_mask = (slot_index>=0).float()
    return cell_to_index,slot_index,cur_detected_cell_mask

class FeatureBlock(nn.Module):
    def __init__(self,dim_in=1,dim_out=1):
        super(FeatureBlock,self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim_in,dim_out,3,padding=1),
            nn.GroupNorm(8,dim_out),
            nn.GELU(),
            nn.Conv2d(dim_out,dim_out,3,padding=1),
            nn.GroupNorm(8,dim_out),
            nn.GELU(),
            )
    def forward(self,x):
        return self.net(x)

class GlobalFeatureExtractor(nn.Module):
    def __init__(self,dim_in=3,width=32):
        super(GlobalFeatureExtractor,self).__init__()

        self.width = width
        self.e1 = FeatureBlock(dim_in,width)
        self.e2 = FeatureBlock(width,2*width)
        self.e3 = FeatureBlock(2*width,4*width)
        self.mid = FeatureBlock(4*width,4*width)
        self.d3 = FeatureBlock(8*width,4*width)
        self.d2 = FeatureBlock(6*width,2*width)
        self.d1 = FeatureBlock(3*width,width)
        self.pool = nn.MaxPool2d(2,ceil_mode=True)
    def forward(self,x):

        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        m = self.mid(self.pool(s3))
        d3 = self.d3(torch.cat([F.interpolate(m,size=s3.shape[-2:],mode='bilinear',align_corners=False),s3],1))
        d2 = self.d2(torch.cat([F.interpolate(d3,size=s2.shape[-2:],mode='bilinear',align_corners=False),s2],1))
        d1 = self.d1(torch.cat([F.interpolate(d2,size=s1.shape[-2:],mode='bilinear',align_corners=False),s1],1))

        return [d1,d2,d3]

class Regressor(nn.Module):
    def __init__(self,nchw=(1,3,129,129),patch_size=65,box_margin=32,n_genes=117,max_num_cells=10,width=32,device='cpu',debug_info=False,largest_remainder=True):
        super(Regressor,self).__init__()
        self.nchw = nchw
        self.patch_size = patch_size
        self.box_margin = box_margin
        self.crop_size = patch_size+2*box_margin
        self.n_genes = n_genes
        self.max_num_cells = max_num_cells
        self.width = width
        self.device = device
        self.debug_info = debug_info
        self.largest_remainder = largest_remainder
        self.unet = GlobalFeatureExtractor(nchw[1],width)
        self.pool_dim = 7*width
        self.regressor = nn.Linear(self.pool_dim,self.n_genes)
        weight_ones = torch.ones(1,max_num_cells)
        self.register_buffer("weight_ones", weight_ones)
        bias_ones = torch.zeros(1)
        self.register_buffer("bias_ones", bias_ones)

    def MaskPooling(self,maps,object_labeled_mask,slot_index,cur_detected_cell_mask):

        N,M = slot_index.shape
        out = torch.zeros(N,M,self.pool_dim,device=maps[0].device,dtype=maps[0].dtype)
        for i in range(N):
            cells = torch.nonzero(cur_detected_cell_mask[i]>0).squeeze(1)
            if len(cells)==0:
                continue
            own = (object_labeled_mask[i].unsqueeze(0)==slot_index[i,cells].view(-1,1,1)).float()
            own = F.pad(own,(self.box_margin,self.crop_size-self.box_margin-own.shape[-1],self.box_margin,self.crop_size-self.box_margin-own.shape[-2]))
            pooled = []
            for cur_map in maps:
                own_cur = own.unsqueeze(1)
                if own_cur.shape[-2:]!=cur_map.shape[-2:]:
                    own_cur = F.interpolate(own_cur,size=cur_map.shape[-2:],mode='area')
                pooled.append((cur_map[i:i+1]*own_cur).sum((2,3))/own_cur.sum((2,3)).clamp(min=1e-3))
            out[i,cells] = torch.cat(pooled,1)
        return out

    def Shares(self,cell,cur_detected_cell_mask):

        denom = cell.sum(dim=1,keepdim=True)
        uniform = cur_detected_cell_mask.unsqueeze(-1)/cur_detected_cell_mask.sum(dim=1,keepdim=True).clamp(min=1.0).unsqueeze(-1)
        return torch.where(denom>1e-12,cell/denom.clamp(min=1e-12),uniform)

    def LargestRemainder(self,x,gene_expression,cur_detected_cell_mask):

        base = torch.floor(x)
        n_active = cur_detected_cell_mask.sum(dim=1,keepdim=True).long()
        rem = (gene_expression-base.sum(dim=1)).round().long().clamp(min=0)

        rem = torch.minimum(rem,n_active)
        frac = (x-base).masked_fill(cur_detected_cell_mask.unsqueeze(-1)<=0,-1.0)
        order = torch.argsort(frac,dim=1,descending=True)
        rank = torch.argsort(order,dim=1)
        return base+(rank<rem.unsqueeze(1).clamp(min=0)).to(x.dtype)

    def forward(self,images,spot_images,gene_expression,cur_human_annotation=None,cur_detected_cell_mask=None,epoch_cur=-1,batch_idx=None,mode='step4',object_labeled_mask=None,slot_index=None):

        maps = self.unet((images-0.5)/0.25)
        out = self.MaskPooling(maps,object_labeled_mask,slot_index,cur_detected_cell_mask)
        out = F.softplus(self.regressor(out))*cur_detected_cell_mask.unsqueeze(-1)
        spot = out.permute(0,2,1)
        spot = F.linear(spot,self.weight_ones,self.bias_ones)
        spot = spot.permute(0,2,1).squeeze()
        if out.size(0)==1:
            spot = spot.unsqueeze(0)
        if gene_expression is None:
            return spot, out

        x = gene_expression.unsqueeze(1)*self.Shares(out,cur_detected_cell_mask)
        if not self.largest_remainder:
            return spot, x
        reg = self.LargestRemainder(x,gene_expression,cur_detected_cell_mask)
        cell = reg.detach()+(x-x.detach())
        return spot, cell
