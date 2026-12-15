import glob, json, os, numpy as np, nibabel as nib
from scipy.ndimage import gaussian_filter
R="/home/minsukc/vggt-latent-fusion"
def xyz(p): return np.transpose(np.asarray(nib.load(p).dataobj, dtype=np.float32),(2,1,0))
def psnr(v,gt,m,c):
    v=np.clip(v,0,None)*c; return float(10*np.log10(1/max(((v-gt)**2)[m].mean(),1e-10)))
res=[]
for sd in sorted(d for d in glob.glob(f"{R}/scratch/interp/eval60/*_*60/out/*") if os.path.exists(f"{d}/manifest.json")):
    c=xyz(f"{sd}/mask.nii.gz")>.5; m=(xyz(f"{sd}/mask_heart_pad10.nii.gz")>.5)&c
    res.append(np.mean([psnr(gaussian_filter(g:=xyz(f"{sd}/gt/gt_t{t:02d}.nii.gz"),[0,2,2]),g,m,c) for t in range(0,60,5)]))
print(len(res), np.mean(res))
