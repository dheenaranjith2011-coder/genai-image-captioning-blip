## Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT: 
To develop an interactive image captioning application that accepts user-uploaded images, processes them using a vision-enabled AI model through the Groq API, and generates meaningful textual descriptions. The application provides a user-friendly interface using the Gradio framework.

### DESIGN STEPS:

#### STEP 1:
 Install the required Python libraries, including Gradio, Groq, Pillow and python-dotenv. Create a .env file and configure the Groq API key for authentication.

#### STEP 2:
 Develop an image captioning function using the Groq API. Convert the uploaded image into Base64 format and send it to the vision-enabled Qwen model to generate a descriptive caption.

#### STEP 3:
 Create an interactive web interface using Gradio. Add an image upload component and a text output component to display the generated caption. Launch the application and test it with different images.

### PROGRAM:
```python

# Name : Dheenadhaya.S.R.
# Register No : 212225040073

import os
import io
import base64
import gradio as gr

from PIL import Image
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def image_to_base64(image):
    byte_arr = io.BytesIO()
    image.save(byte_arr, format="PNG")

    return base64.b64encode(
        byte_arr.getvalue()
    ).decode("utf-8")


def captioner(image):

    if image is None:
        raise gr.Error("Please upload an image.")

    try:
        base64_image = image_to_base64(image)

        response = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Generate a clear and descriptive caption for this image in one or two sentences."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_completion_tokens=300
        )

        return response.choices[0].message.content

    except Exception as e:
        raise gr.Error(f"Groq API Error: {str(e)}")


demo = gr.Interface(
    fn=captioner,
    inputs=gr.Image(
        label="Upload Image",
        type="pil"
    ),
    outputs=gr.Textbox(
        label="Generated Caption"
    ),
    title="Image Captioning Application",
    description="Generate descriptive captions for images using Groq AI.",
    examples=[
        "christmas_dog.jpeg",
        "bird_flight.jpeg",
        "cow.jpeg"
    ]
)

demo.launch()
```

### OUTPUT:
 <img width="1046" height="544" alt="cow2" src="https://github.com/user-attachments/assets/7a05f6d8-8178-4036-b066-488bf5295f79" />



### RESULT: 
Thus, the image captioning prototype was successfully developed using the Groq API and Gradio framework. The application accepts user-uploaded images, analyzes their visual content and generates meaningful textual captions.
