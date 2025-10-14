import tensorflow as tf
import tensorflow_datasets as tfds

try:
    dataset, info = tfds.load('imdb_reviews', with_info=True, as_supervised=True)

    encoder = info.features['text'].encoder
    print('Tamanho do vocabulário: {}'.format(encoder.vocab_size))
    print(encoder)

except Exception as e:
    print(f"Erro: {e}")
