PRODIGY_GA_04 - Image-to-Image Translation with cGAN (Pix2Pix)
Task Description

Implement an image-to-image translation model using a Conditional Generative Adversarial Network (cGAN) called Pix2Pix.

Objective

The objective of this project is to train a Pix2Pix-based Conditional GAN capable of translating an input image into a corresponding target image. The model learns the mapping between paired images using adversarial training.

Dataset
Dataset: Edges2Shoes
Source: Official Pix2Pix Dataset
Input: Edge/Sketch Images
Target: Real Shoe Images
Technologies Used
Python
PyTorch
GAN (Generative Adversarial Network)
Pix2Pix Architecture
Pillow
Torchvision
Project Structure
pix2pix_project/
│
├── train/
├── dataset.py
├── model.py
├── train.py
├── generate.py
├── generator.pth
├── requirements.txt
└── README.md
Workflow
Load paired images from the Edges2Shoes dataset.
Split each image into input and target halves.
Train the Generator and Discriminator networks.
Save the trained Generator model.
Generate translated output images from edge inputs.
Results

The Pix2Pix cGAN model was successfully implemented and trained on a subset of the Edges2Shoes dataset. The project demonstrates the complete workflow of image-to-image translation using adversarial learning.

Future Improvements
Use full U-Net Generator architecture.
Use PatchGAN Discriminator.
Train on larger datasets.
Train using GPU for improved output quality.