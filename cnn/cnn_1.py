import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np


#baixando imagem de biblioteca mnist

(x_treino,y_treino),(x_teste,y_teste)=tfds.as_numpy( ##importante entender que declarei duas tuplas na variáveis pois o python permite desempacotar o resultado que seria: resultado[0, 1]
tfds.load('mnist',
split=['train', 'test'],
batch_size=-1,
as_supervised=True,
shuffle_files=True
))

img_index = 8888
print("O digito da imagem", y_treino[img_index])
plt.imshow(x_treino[img_index].reshape(28,28),cmap='Greys')
plt.show()

forma = x_treino.shape
print(forma)

#remodelando e normalizando as imagens

x_treino = x_treino.astype('float32')
x_teste = x_teste.astype('float32')
x_treino /= 255
x_teste /= 255
print('Forma de x_treino: ', x_treino.shape)
print('Qtde de imagens em x_treino: ', x_treino.shape[0])
print('Qtde de imagens em x_teste: ', x_teste.shape[0])

