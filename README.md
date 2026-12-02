# st2sc

**Requirements**
- Pytorch
- Torchvision
- Numpy
- Scipy
- Pandas
- Matplotlib
- Scikit-image
- H5py
- Anndata
- Tqdm
- Tifffile
- Pillow

**Running st2sc with Visium sample**

Required files: H&E images, filtered_feature_bc_matrix.h5, tissue_positions.csv, scalefactors_json.json

```
python main.py --experiment_type visium --experiment_name YOUR_EXP \
    --visium_image PATH/image.tif \
    --visium_counts PATH/filtered_feature_bc_matrix.h5 \
    --visium_positions PATH/spatial/tissue_positions.csv \
    --visium_scalefactors PATH/spatial/scalefactors_json.json
```
