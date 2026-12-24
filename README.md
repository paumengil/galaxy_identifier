# Galaxy identifier
This is a learning project to learn how to create an ML model. This model has used resnet18 as a base model and it has been trained for 20 epochs (8 epochs with `fine_tune` and 12 more with `fit_one_cycle`) and using data augmentation. On the validation set (20% of the images, 400 galaxies) it has an error rate of 3.5%.

I made it following the [fast.ai](https://course.fast.ai/) course. The data preparation and the training were done in Google Colab notebooks.

## Training Data
I have used the data from the Galaxy Zoo 1 (Table 2 of Lintott et al. 2011: the galaxies with spectra in the SDSS DR7) to label the galaxies and the SDSS to obtain the pictures of the galaxies.

The data from the Galaxy Zoo has its own definite labels based on its own criteria, but I wanted to create my own:

1. First, I have eliminated galaxies that are too far away or too close to be labeled clearly. To do so I have obtained the redshift of the galaxies from the spectra of the SDSS. Those galaxies with unsure redshift (`zWarning` different from 0) were discarded as they were a very low percentage of the sample (less than 0.4%).
2. Second, I plotted the uncertainty of the galaxies (the mean fraction of "don't know" votes, `p_dk`, in redshift bins of 0.01) vs the redshift and discarded the galaxies with a redshift where the uncertainty started to grow. I did it in two steps: first I kept the galaxies with 0.01 < z < 0.3 to remove the tails of the distribution, and then the ones with 0.03 < z < 0.24, because the uncertainty was high at both ends.
3. Third, I labeled the galaxies if at least 70% of the people who classified them agreed.
4. After that, as I had nearly 360,000 labeled galaxies (about 239,000 ellipticals and 121,000 spirals, from the initial 667,944) and this was a mere exercise, I selected 2,000 galaxies (1,000 from each group: ellipticals and spirals) and trained the model with them.

## Structure
- **app.py**: Script where the interface in Streamlit is created. It needs the model, the files with the pictures of the example galaxies and the folder .streamlit with the .toml file with the style of the app.
- **learn18_20_da.pkl**: Model I fine-tuned to differentiate spiral galaxies from elliptical ones.
- **spiral_example.jpg**: Spiral galaxy image as example.
- **elliptical_example.jpg**: Elliptical galaxy image as example.
- **.streamlit/config.toml**: File defining the style of the app.
- **requirements.txt**: Python packages needed to run the app.

## How to run
You can use it clicking this link [galaxyidentifyer](https://galaxyidentifier.streamlit.app/) or download it and run it in your computer. 
I used Python 3.13. From the project folder (Windows):

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

The line `pathlib._local.PosixPath = pathlib.WindowsPath` in `app.py` is there to be able to open on Windows a model exported from Colab (Linux).

## Use of AI declaration
Claude (Anthropic) was used as a tutor to understand the extraction of the training data, the training with fast.ai and the use of Streamlit. It also suggested some code snippets, wrote the theme file (`.streamlit/config.toml`), downloaded the example images and helped revise the texts of the app and this README. The data preparation, the training and the app were coded by me.
