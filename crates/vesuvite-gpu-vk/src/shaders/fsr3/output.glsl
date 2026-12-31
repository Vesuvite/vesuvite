#define vesuviteEnd_rw_internal_upscaled_color imageSize(rw_internal_upscaled_color)
#define vesuviteEnd_rw_new_locks imageSize(rw_new_locks)
#define vesuviteEnd_rw_upscaled_output min(imageSize(rw_upscaled_output), UpscaleSize())
#undef imageStore
#define imageStore(i, p, v) if (vesuviteInside(p, vesuviteEnd_##i)) imageStore(i, p, v)
