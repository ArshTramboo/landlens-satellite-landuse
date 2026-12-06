\# LandLens: Satellite Land-Use Classifier (EuroSAT + ResNet18)



Fine-tunes a pretrained ResNet18 to classify 64x64 Sentinel-2 satellite tiles into 10 land-use classes, plus a script that cuts a larger satellite image into tiles and paints a land-use map.



\## Results



\- Dataset: \[EuroSAT](https://github.com/phelber/EuroSAT), 27,000 tiles, 10 classes

\- Split: 80/20 random split (seed 42)

\- Best validation accuracy: \*\*97.4%\*\* (epoch 4 of 5)

\- Weakest classes: PermanentCrop (precision 0.94) and Pasture (recall 0.94)

\- Training: PyTorch, mixed precision, batch size 64, AdamW (lr 3e-4), about 1-2 minutes per epoch on a 4 GB laptop GPU (RTX 3050)



!\[Sample predictions](images/sample\_predictions.png)



17 of 20 randomly chosen validation tiles were correct. The 3 mistakes are all between look-alike vegetation and crop classes.



\## Limitations (what I found)



\- \*\*Optimistic score.\*\* The random split puts neighboring tiles on both sides, and the best epoch was picked using the validation set. A separate test set and a location-based split would be stricter.

\- \*\*Domain gap.\*\* I tried the model on high-resolution satellite images of Dal Lake, Srinagar. About two thirds of the tiles came out as HerbaceousVegetation, the city was labeled as vegetation, and only parts of the lake were labeled as water. EuroSAT tiles are soft 10 m Sentinel-2 images, while my test images were much sharper. The images are not included here because of imagery licensing.

\- \*\*Blurring did not fix it.\*\* Gaussian blur of 0, 1 and 2 gave 67% vegetation, 74% vegetation, and 100% SeaLake respectively.

\- The model is meant for true-color, Sentinel-2-like imagery at about 10 m per pixel.



\## Run it



```

pip install -r requirements.txt

python train.py                      # downloads EuroSAT, trains, saves model.pt

python sample\_figure.py              # 20 random validation tiles, true vs predicted

python tile\_map.py your\_image.png    # saves your\_image\_map.png

```



For GPU training, install PyTorch from pytorch.org with the CUDA build that matches your driver.



\## Next steps



\- Training-time augmentation (blur, sharpness, color jitter) to reduce the domain gap

\- A separate test set and a location-based split

\- Hand-labeled Dal Lake tiles to measure accuracy on my own region



\## Notes



Built with AI assistance (Claude). I ran and tested every step and can explain the pipeline. Data: EuroSAT (Helber et al., 2019). Contains modified Copernicus Sentinel data.

