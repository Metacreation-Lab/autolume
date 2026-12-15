# Tools

The Tools screen gathers three utilities in a single grid: [Projection](#projection), [Upscaling](#upscaling), and [Model Mixing](#model-mixing).

## Projection

The Projection tool allows loading a target image, a text prompt, or a combination of both, to find the closest corresponding latent vector of a trained model. Different methods are provided to search for the corresponding latent vector that you can choose from. The output is the calculated vector plus a process video showing the search process.

![](assets/offline-modules-projection-module-01.png)

The following options are available for projection:

- Models: Select the .pkl file of the model used for projection.
- Target Image: Choose a single image that should be found in the model.
- Target Text: Provide a description of an image that should be found in the model.
- Save Path: Specify the path where the closest match should be saved. The saved result includes the position in the model and the closest match.
- Save Video: Select this option to save a video of the process of finding the closest match.
- Seed: Select a seed to ensure consistent results for the closest match.
- Learning Rate: Adjust the learning rate of the projection to control convergence speed. Higher values result in faster projections but may be less accurate.
- Steps: Determine the number of steps for the projection. Higher values increase accuracy but require more time.
- Use VGG: Enable this option to use the VGG16 network for calculating image distance based on general features rather than pixel-by-pixel comparisons.
- Use CLIP: Enable this option to use the CLIP network for calculating image and text distance based on general features rather than pixel-by-pixel comparisons.
- Use Pixel: Enable this option to use pixel distance for image comparison. This puts more weight on pixel similarity between the match and the target.
- Use Penalty: Enable this option to penalize large update steps, resulting in a smoother projection and avoiding local minimums.
- Use Center: Enable this option to use an additional center crop as the target image. This can improve matching accuracy but may reduce overall accuracy.

## Upscaling

The Upscaling tool, also called super resolution, upscales image and video files with an AI model for higher resolution distribution of your work. The output is always 4 times the input resolution. It works on any file, so a common workflow is to record a performance at the base resolution of your model on the [Perform](perform.md) screen and enlarge the recording here afterwards. This keeps the frame rate high while you play and moves the cost of upscaling to a step where time does not matter.

![](assets/offline-modules-upscaling-01.png)

The following options are available:

- Input Files: Select the images or videos to upscale. Multiple files can be selected at once and they are processed one after the other.
- Save Path: Specify the directory where the results are written.
- Model: Choose which model does the upscaling. Quality is the default and runs 4xNomosWebPhoto_RealPLKSR, the same model dataset preparation uses. It gives the sharpest results. Fast runs 4xLSDIRCompactC3, the same model the live display uses, and is several times faster. The model weights are downloaded when processing starts, so the first run with a given model needs an internet connection.

Video files keep their frame rate and their audio track. Processing runs in the background and a progress dialog shows the current file and an estimated time remaining, so a long job can be cancelled.

## Model Mixing

This tool provides the ability to mix two trained models to make a new model. It works based on selecting parts of one model and parts of a different model, thereby mixing the features of the two models. Mixing works with StyleGAN2 models only; selecting a StyleGAN3 model shows a popup and leaves the field unchanged.

![](assets/offline-modules-model-mixing-01.png)

Mixing gives coherent results when the two models are related: one was trained by resuming from the other, or both were resumed from the same model. Their layers then still represent similar features, so coarse structure can come from one model and fine detail from the other. Models trained independently can still be combined, but the result is usually abstract or noisy rather than a blend of the two.

To mix two models, specify the following:

- Model 1: Select the .pkl file of the first model to be mixed.
- Model 2: Select the .pkl file of the second model to be mixed.

After pressing "Combine," you can select the layers to be used from each model. The layers are listed in order, from early to late layers. While lower-resolution layers (e.g. 4x4, 8x8, 16x16) correspond to coarse and higher-level features, higher-resolution layers correspond to fine features and textures. This can be used to determine what type of features the mixed model inherits from each source. Each layer can also be expanded to select detailed components for advanced mixing. Additionally, features can be removed from the mix. This can be useful when one of the models generates images of higher resolution, and you want to align the resolution with the lower-resolution model.

![](assets/offline-modules-model-mixing-02.png)

Some models are narrower than others at the same resolution (for example the 256x256 FFHQ model). Where the two models differ in width, neighbouring resolutions must come from the same model, so selecting one of them switches the linked ones along with it. A choice that cannot be connected is greyed out, and hovering it explains why; removing the higher resolutions usually makes it available.

Finally, you have the option to save the mixed model as a new .pkl file, which can be used anywhere in Autolume. If a model with that name already exists, the popup warns you and the button reads "Overwrite".

For real-time model mixing on the Perform screen, see [Model Mixing (real-time)](perform.md#model-mixing-real-time).
