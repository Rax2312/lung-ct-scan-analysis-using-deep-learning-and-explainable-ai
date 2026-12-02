import tkinter as tk
from tkinter import filedialog
from PIL import ImageTk, Image
from keras.models import load_model, Sequential
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib import cm

model = load_model("D:/Chrome Downloads/myseqmodel.keras")

def predict_image(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0
    prediction = model.predict(img)
    
    if prediction.shape[1] == 1:
        if prediction[0][0] > 0.5:
            result = "Malignant"
        else:
            result = "Benign"
    else:
        predicted_class = np.argmax(prediction, axis=1)
        if predicted_class[0] == 1:
            result = "Malignant"
        else:
            result = "Benign"
    
    return result


def gradcam_visualization(file_path):
    for widget in canvas_frame.winfo_children():
        widget.destroy()

    img = load_img(file_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    model2 = Sequential()
    for layer in model.layers[:-3]:
        model2.add(layer)

    images = tf.Variable(img_array, dtype=float)

    with tf.GradientTape() as tape:
        pred = model2(images, training=False)
        class_idxs_sorted = np.argsort(pred.numpy().flatten())[::-1]
        loss = pred[0][class_idxs_sorted[0]]

    grads = tape.gradient(loss, images)
    dgrad_abs = tf.math.abs(grads)
    dgrad_max_ = np.max(dgrad_abs, axis=3)[0]

    arr_min, arr_max = np.min(dgrad_max_), np.max(dgrad_max_)
    grad_eval = (dgrad_max_ - arr_min) / (arr_max - arr_min + 1e-18)

    red_cmap = cm.get_cmap('Reds')
    grad_red = red_cmap(grad_eval)[:, :, :3]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(load_img(file_path))
    axes[0].set_title('Original Image')

    i = axes[1].imshow(grad_eval, cmap='Reds', alpha=1)
    axes[1].set_title('Gradient Map')

    axes[2].imshow(load_img(file_path), cmap='gray')
    axes[2].imshow(grad_red, alpha=0.5)
    axes[2].set_title('Image with Gradient Map Overlay')

    fig.colorbar(i, ax=axes[1])
    canvas = FigureCanvasTkAgg(fig, master=canvas_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

def upload_and_classify_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        img = Image.open(file_path)
        img = img.resize((300, 300))
        img = ImageTk.PhotoImage(img)
        panel_img.configure(image=img)
        panel_img.image = img

        result = predict_image(file_path)
        label_result.config(text=f"Prediction: {result}", font=("Arial", 20, "bold"), fg="#FF0000" if result == "Malignant" else "#00FF00")

        gradcam_visualization(file_path)

root = tk.Tk()
root.title("Lung Cancer Classifier")
root.geometry("1200x800")
root.state("zoomed")  

bg_image_path = "D:/Chrome Downloads/GUI BG.jpg"
bg_image = Image.open(bg_image_path)
bg_photo = ImageTk.PhotoImage(bg_image)

def update_background(event=None):
    bg_resized = bg_image.resize((root.winfo_width(), root.winfo_height()), Image.LANCZOS)
    bg_photo_resized = ImageTk.PhotoImage(bg_resized)
    bg_label.configure(image=bg_photo_resized)
    bg_label.image = bg_photo_resized

bg_label = tk.Label(root)
bg_label.place(relwidth=1, relheight=1)
update_background()
root.bind("<Configure>", update_background)


main_frame = tk.Frame(root)
main_frame.pack(fill=tk.BOTH, expand=True)

canvas = tk.Canvas(main_frame)
scrollbar = tk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
scrollable_frame = tk.Frame(canvas)

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(
        scrollregion=canvas.bbox("all")
    )
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

scrollbar.pack(side="right", fill="y")
canvas.pack(side="left", fill="both", expand=True)

content_frame = tk.Frame(scrollable_frame, bg="#e0e0e0", bd=2, relief="raised")
content_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)

title = tk.Label(content_frame, text="Lung Cancer Classifier", font=("Helvetica", 24, "bold"), bg="#e0e0e0", fg="black")
title.pack(pady=20)

panel_img = tk.Label(content_frame, bg="#e0e0e0")
panel_img.pack(pady=10)

label_result = tk.Label(content_frame, text="", font=("Arial", 20), bg="#e0e0e0", fg="black")
label_result.pack(pady=10)

button_upload_classify = tk.Button(content_frame, text="Upload and Classify Image", command=upload_and_classify_image, font=("Arial", 16, "bold"), bg="green", fg="white", width=20)
button_upload_classify.pack(pady=10)

canvas_frame = tk.Frame(scrollable_frame, bg="#e0e0e0", bd=2, relief="raised")
canvas_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)

root.mainloop()
