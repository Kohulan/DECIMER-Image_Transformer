"""The DECIMER 2 model built from a training checkpoint, and its greedy decoder.

Shared by training/Repack_model.py (checkpoint -> SavedModel) and
training/Predictor_usingCheckpoints.py (predict with the checkpoint). Nothing runs at
import: the scripts call load_checkpoint_model() and wrap the result.
"""
from typing import List
from typing import Tuple

import tensorflow as tf

import decimer_v2_model.config as config
import decimer_v2_model.Efficient_Net_encoder as Efficient_Net_encoder
import decimer_v2_model.Transformer_decoder as Transformer_decoder
import DECIMER.utils as utils

# Image parameters
IMG_EMB_DIM = (16, 16, 512)
IMG_EMB_DIM = (IMG_EMB_DIM[0] * IMG_EMB_DIM[1], IMG_EMB_DIM[2])
IMG_SHAPE = (512, 512, 3)

# Network parameters
N_LAYERS = 6
D_MODEL = 512
D_FF = 2048
N_HEADS = 8

REPLICA_BATCH_SIZE = 1


def build_models(vocab_len: int, max_len: int):
    """(optimizer, encoder, transformer) of the DECIMER 2 architecture, untrained."""
    model_config = config.Config()
    model_config.initialize_encoder_config(
        image_embedding_dim=IMG_EMB_DIM,
        preprocessing_fn=tf.keras.applications.efficientnet.preprocess_input,
        backbone_fn=Efficient_Net_encoder.get_efficientnetv2_backbone,
        image_shape=IMG_SHAPE,
        do_permute=IMG_EMB_DIM[1] < IMG_EMB_DIM[0],
    )
    model_config.initialize_transformer_config(
        vocab_len=vocab_len,
        max_len=max_len,
        n_transformer_layers=N_LAYERS,
        transformer_d_dff=D_FF,
        transformer_n_heads=N_HEADS,
        image_embedding_dim=D_MODEL,
    )
    return config.prepare_models(
        encoder_config=model_config.encoder_config,
        transformer_config=model_config.transformer_config,
        replica_batch_size=REPLICA_BATCH_SIZE,
        verbose=0,
    )


def load_checkpoint_model(tokenizer, max_length: int, checkpoint_path: str):
    """The DECIMER_Predictor for the latest checkpoint in checkpoint_path."""
    optimizer, encoder, transformer = build_models(
        len(tokenizer.word_index), max_length
    )
    ckpt = tf.train.Checkpoint(
        encoder=encoder, transformer=transformer, optimizer=optimizer
    )
    ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=50)
    if ckpt_manager.latest_checkpoint:
        ckpt.restore(tf.train.latest_checkpoint(checkpoint_path))
    return DECIMER_Predictor(encoder, tokenizer, transformer, max_length)


def detokenize_output(predicted_array: tf.Tensor, tokenizer) -> str:
    """This function takes the predicted array of tokens and returns the
    predicted SMILES string.

    Args:
        predicted_array (tf.Tensor): Transformer Decoder output array (predicted tokens)
        tokenizer (tf.keras.tokenizer): Output tokenizer

    Returns:
        str: SMILES string
    """
    outputs = [tokenizer.index_word[i] for i in predicted_array[0].numpy()]
    prediction = (
        "".join([str(elem) for elem in outputs])
        .replace("<start>", "")
        .replace("<end>", "")
    )
    return prediction


def detokenize_output_add_confidence(
    predicted_array: tf.Tensor,
    confidence_array: tf.Tensor,
    tokenizer,
) -> List[Tuple[str, float]]:
    """This function takes the predicted array of tokens as well as the
    confidence values returned by the Transformer Decoder and returns a list of
    tuples that contain each token of the predicted SMILES string and the
    confidence value.

    Args:
        predicted_array (tf.Tensor): Transformer Decoder output array (predicted tokens)
        confidence_array (tf.Tensor): confidence value of each predicted token
        tokenizer (tf.keras.tokenizer): Output tokenizer

    Returns:
        List[Tuple[str, float]]: (token, confidence) for each predicted token
    """
    prediction_with_confidence = [
        (
            tokenizer.index_word[predicted_array[0].numpy()[i]],
            confidence_array[i].numpy(),
        )
        for i in range(len(confidence_array))
    ]
    decoded_prediction_with_confidence = list(
        [(utils.decoder(tok), conf) for tok, conf in prediction_with_confidence[1:-1]]
    )
    decoded_prediction_with_confidence.append(prediction_with_confidence[-1])
    return decoded_prediction_with_confidence


class DECIMER_Predictor(tf.Module):
    """This is a class which takes care of inference.

    The inference begins with the start token (<start>) and ends when
    the end token (<end>) is met. This class can only work with
    tf.Tensor objects.
    """

    def __init__(self, encoder, tokenizer, transformer, max_length):
        """Store the model, the tokenizer and the maximum output length.

        Args:
            encoder (tf.keras.model):  The encoder model
            tokenizer (tf.keras.tokenizer): Output tokenizer, defines which character is assigned to what token
            transformer (tf.keras.model):  The transformer model
            max_length (int): Maximum length of a string which can get predicted
        """
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.transformer = transformer
        self.max_length = max_length

    def __call__(self, Decoded_image):
        """Greedy decode of one image (the output of pre_process.decode_image).

        Args:
            Decoded_image (tf.Tensor): Input array in tf.Eagertensor format.

        Returns:
            Tuple[tf.Tensor, tf.Tensor]: predicted tokens, confidence values
        """
        assert isinstance(Decoded_image, tf.Tensor)

        _image_batch = tf.expand_dims(Decoded_image, 0)
        _image_embedding = self.encoder(_image_batch, training=False)

        start_token = tf.cast(
            tf.convert_to_tensor([self.tokenizer.word_index["<start>"]]), tf.int32
        )
        end_token = tf.cast(
            tf.convert_to_tensor([self.tokenizer.word_index["<end>"]]), tf.int32
        )

        output_array = tf.TensorArray(dtype=tf.int32, size=0, dynamic_size=True)
        output_array = output_array.write(0, start_token)
        confidence_array = tf.TensorArray(dtype=tf.float32, size=0, dynamic_size=True)

        for t in tf.range(self.max_length):
            output = tf.transpose(output_array.stack())
            combined_mask = Transformer_decoder.create_masks_decoder(output)

            # predictions.shape == (batch_size, seq_len, vocab_size)
            prediction_batch = self.transformer(
                output, _image_embedding, training=False, look_ahead_mask=combined_mask
            )

            # select the last word from the seq_len dimension
            predictions = prediction_batch[:, -1:, :]  # (batch_size, 1, vocab_size)

            predicted_id = tf.cast(tf.argmax(predictions, axis=-1), tf.int32)
            # works eagerly and inside tf.function (int(tensor) only works eagerly)
            confidence = tf.gather(predictions[0, 0], predicted_id[0, 0])
            output_array = output_array.write(t + 1, predicted_id[0])
            confidence_array = confidence_array.write(t + 1, confidence)
            if predicted_id == end_token:
                break
        output = tf.transpose(output_array.stack())

        return output, confidence_array.stack()
