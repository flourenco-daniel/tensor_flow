import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np

(x_treino,y_treino),(x_teste,y_teste)=tfds.as_numpy(
tfds.load('mnist',
split=['train', 'test'],
batch_size=-1,
as_supervised=True,
shuffle_files=True
))

img_index = 8888
print("O digito da imagem", y_treino[img_index])
plt.imshow(x_treino[img_index].reshape(28,28),cmap='Greys')
plt.axis('off')
plt.savefig('mnist_example.png', dpi=150, bbox_inches='tight')