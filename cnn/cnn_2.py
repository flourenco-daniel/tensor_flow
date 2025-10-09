from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Dropout, Flatten, MaxPooling2D
from cnn_1 import x_teste, x_treino, y_teste, y_treino
import matplotlib.pyplot as plt

model = Sequential()
model.add(Conv2D(23,kernel_size=(3,3), input_shape=(28,28,1)))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Flatten())
model.add(Dense(128,activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(10,activation='softmax'))

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x=x_treino,y=y_treino, epochs=10)

model.evaluate(x_teste, y_teste)

img_pred_index = 1000
plt.imshow(x_teste[img_pred_index].reshape(28, 28), cmap='Greys')
plt.show()
pred = model.predict(x_teste[img_pred_index].reshape(1,28,28,1))
print("O modelo CNN prevê que o dígito na imatem é: ", pred.argmax())