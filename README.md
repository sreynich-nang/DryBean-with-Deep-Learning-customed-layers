## Dry Bean Classification Using Deep Neural Network

This project implements a deep learning model for multi-class classification of dry beans using **TensorFlow** and **Keras**. The architecture is inspired by the research paper:

> Md. Mahadi Hasan, Muhammad Usama Islam, Muhammad Jafar Sadeq, *A Deep Neural Network for Multi-class Dry Beans Classification*, 2021 24th International Conference on Computer and Information Technology (ICCIT), Dec 2021. [DOI: 10.1109/ICCIT54785.2021.9689905](http://researchgate.net/publication/358206966_A_Deep_Neural_Network_for_Multi-class_Dry_Beans_Classification)

### Model Architecture

The model is built as a **Sequential neural network** with multiple layers, designed for classifying dry beans into **7 classes**. Below is a detailed description of each layer:

1. **Input Layer**
   - Takes **16 features** as input.
   - Followed by a **Dense layer with 87 neurons** and **ReLU activation**.
   
2. **Hidden Layers**
   - Dense layers with decreasing neurons: **77, 65, 63, 59, 57, 32, 21, 16, 13, 11**.
   - All hidden layers use **ReLU activation** to introduce non-linearity.
   
3. **Batch Normalization**
   - Applied multiple times after some hidden layers to stabilize training and improve performance.
   
4. **Dropout Layers**
   - **Dropout rate of 20%** is applied after some batch normalization layers to reduce overfitting.
   
5. **Output Layer**
   - Dense layer with **7 neurons** (corresponding to 7 dry bean classes) and **Softmax activation** for multi-class classification.

### Layer Sequence in Code
```python
import tensorflow as tf

mmx = tf.keras.models.Sequential()

mmx.add(tf.keras.layers.Dense(87, input_dim=16, activation=tf.nn.relu))
mmx.add(tf.keras.layers.Dense(77, activation=tf.nn.relu))
mmx.add(tf.keras.layers.BatchNormalization())
mmx.add(tf.keras.layers.Dropout(0.2))
mmx.add(tf.keras.layers.Dense(65, activation=tf.nn.relu))
mmx.add(tf.keras.layers.Dense(63, activation=tf.nn.relu))
mmx.add(tf.keras.layers.BatchNormalization())
mmx.add(tf.keras.layers.Dropout(0.2))
mmx.add(tf.keras.layers.Dense(59, activation=tf.nn.relu))
mmx.add(tf.keras.layers.Dense(57, activation=tf.nn.relu))
mmx.add(tf.keras.layers.BatchNormalization())
mmx.add(tf.keras.layers.Dropout(0.2))
mmx.add(tf.keras.layers.Dense(32, activation=tf.nn.relu))
mmx.add(tf.keras.layers.Dense(21, activation=tf.nn.relu))
mmx.add(tf.keras.layers.BatchNormalization())
mmx.add(tf.keras.layers.Dropout(0.2))
mmx.add(tf.keras.layers.Dense(16, activation=tf.nn.relu))
mmx.add(tf.keras.layers.Dense(13, activation=tf.nn.relu))
mmx.add(tf.keras.layers.Dense(11, activation=tf.nn.relu))
mmx.add(tf.keras.layers.Dense(7, activation=tf.nn.softmax))
````
## Accuracy & Loss
<p align="center">
  <img src="images/accuracy.jpg" alt="Chat 1" width="200">
  <img src="images/loss.jpg" alt="Chat 2" width="200">
</p>
### References

* Md. Mahadi Hasan, Muhammad Usama Islam, Muhammad Jafar Sadeq, *A Deep Neural Network for Multi-class Dry Beans Classification*, ICCIT 2021.
* [ResearchGate Link](http://researchgate.net/publication/358206966_A_Deep_Neural_Network_for_Multi-class_Dry_Beans_Classification)

---

This model is designed to achieve high accuracy in **dry bean classification**, leveraging deep architectures with batch normalization and dropout to prevent overfitting and enhance generalization.


---
