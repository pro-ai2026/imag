import streamlit as st
import requests
from PIL import Image

file = st.file_uploader('image', type=['jpg', 'png', 'jpeg'])

if st.button('predict') and file:
    image = Image.open(file)
    st.image(image)

    files = requests.post(
        'http://127.0.0.1:8000/predict',
    files={'file': (file.name, file.getvalue(), file.type)}
    )

    if files.status_code == 200:
        res = files.json()
        st.success(res["A"])
    else:
        st.error(files.text)