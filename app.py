import streamlit as st
import pandas as pd
import numpy as np
from fastai.vision.all import *
from io import StringIO as stringio
import pathlib
from pathlib import Path
import altair as alt

if platform.system() == "Windows":
  pathlib._local.PosixPath = pathlib.WindowsPath


st.markdown("# Galaxy identifier")
st.markdown("This is a learning project to learn how to create an ML model. This model has used resnet18 as a base model and it has been trained for 20 epochs (8 epochs with fine_tune and 12 more with fit_one_cycle) and using data augmentation. On the validation set (20% of the images, 400 galaxies) it has an **error rate of 3.5%**.")
with st.expander("Curious about the training data?"):
  st.markdown("""
I have used the data from the **Galaxy Zoo 1** (Table 2 of Lintott et al. 2011: the galaxies with spectra in the SDSS DR7) to label the galaxies and the **SDSS** to obtain the pictures of the galaxies.

The data from the Galaxy Zoo has its own definite labels based on its own criteria, but I wanted to create my own:

1. First, I have eliminated galaxies that are too far away or too close to be labeled clearly. To do so I have obtained the **redshift** of the galaxies from the spectra of the SDSS. Those galaxies with unsure redshift (`zWarning` different from 0) were discarded as they were a very low percentage of the sample (less than 0.4%).
2. Second, I plotted the uncertainty of the galaxies (the mean fraction of "don't know" votes, `p_dk`, in redshift bins of 0.01) vs the redshift and discarded the galaxies with a redshift where the uncertainty started to grow. I did it in two steps: first I kept the galaxies with **0.01 < z < 0.3** to remove the tails of the distribution, and then the ones with **0.03 < z < 0.24**, because the uncertainty was high at both ends.
3. Third, I labeled the galaxies if at least **70%** of the people who classified them agreed.
4. After that, as I had nearly **360,000 labeled galaxies** (about 239,000 ellipticals and 121,000 spirals, from the initial **667,944**) and this was a mere exercise, I selected **2,000 galaxies** (1,000 from each group: **ellipticals** and **spirals**) and trained the model with them.
""")
@st.cache_resource
def model_load():
  learn = load_learner("learn18_20_da.pkl")
  return learn


learn = model_load()

with st.sidebar:
  st.title("Galaxy identifier")
  st.markdown("## Upload an image or click on one of the examples")
  uploaded_im = st.file_uploader("")
  col1, col2 = st.columns(2)

  with col1:
    elliptical_galaxy = Path(__file__).parent / "elliptical_example.jpg"
    st.image(elliptical_galaxy)
    if st.button("Elliptical Galaxy"):
      uploaded_im = elliptical_galaxy 
    
  with col2:
    spiral_galaxy = Path(__file__).parent / "spiral_example.jpg"
    st.image(spiral_galaxy)
    if  st.button("Spiral Galaxy"):
      uploaded_im = spiral_galaxy

st.markdown("## Results")
if uploaded_im is not None:
  
  col1, col2 = st.columns(2)
  with col1:
   string_data = PILImage.create(uploaded_im)
   result,a,probability = learn.predict(string_data)
   df_results = pd.DataFrame({
      "type": list(learn.dls.vocab),
      "probability": probability.tolist()
      })
   st.image(uploaded_im)
  with col2:  
    st.metric("""**It's a ...**""", result, f"{probability[a]:.1%}")
    graphic = alt.Chart(df_results).mark_bar().encode(
      x=alt.X("probability", stack="normalize", axis=alt.Axis(format="%", title=None)),
      color=alt.Color("type", legend=alt.Legend(orient="bottom", title=None))
    ).properties(height=140)
    st.altair_chart(graphic, use_container_width=True)
else:
  st.write("Upload an image or click on one of the examples")
