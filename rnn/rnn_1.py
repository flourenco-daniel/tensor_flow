import tensorflow as tf
import tensorflow_datasets as tfds

dataset, info = tfds.load('imdb_reviews', with_info=True, as_supervised=True)

encoder = info.features['text'].encoder
print('Tamanho do vocabulário: ')
formatted_encoder = format(encoder)
print(formatted_encoder)