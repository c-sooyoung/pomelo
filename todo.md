- Base PtychoModel class
- Base Solver class

- CBEDDataset
    - option to store entire CBED in gpu
    - option to store as amplitude = sqrt_intensity
    - option to change axes of cbed (basically instance.cbed.permute)
    - .rbf() to find bright field radius in pixels
    - .preview() with option: BF, DF