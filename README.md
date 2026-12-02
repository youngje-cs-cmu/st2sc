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

**Setup**

Put `main.py`, `model.py` and `utils.py` in a folder named `st2sc`, then:

```
cd st2sc
pip install torch torchvision numpy scipy pandas matplotlib scikit-image h5py anndata tqdm tifffile pillow
```

**Running st2sc with Visium sample**

Required files: H&E images, filtered_feature_bc_matrix.h5, tissue_positions.csv, scalefactors_json.json

```
python main.py --experiment_type visium --experiment_name YOUR_EXP \
    --visium_image PATH/image.tif \
    --visium_counts PATH/filtered_feature_bc_matrix.h5 \
    --visium_positions PATH/spatial/tissue_positions.csv \
    --visium_scalefactors PATH/spatial/scalefactors_json.json
```

**Output**

Results are written to `st2sc/AGFT_<folder of the image>_YOUR_EXP/`:
- `YOUR_EXP_cells.h5ad`: single-cell expression, with each cell's x/y position on the H&E image
- `YOUR_EXP_cell_mask.npy`: the cell masks, one label image per spot
