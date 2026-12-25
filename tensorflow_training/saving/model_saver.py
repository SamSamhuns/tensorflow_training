import os.path as osp
from functools import partial

import tensorflow as tf
import tensorflow_model_optimization as tfmot
from tensorflow_training.pipelines import representative_data_gen as repr_data_gen


def load_model(model_path: str):
    """Load a model that save_model or the checkpoint callback saved."""
    with (
        tfmot.quantization.keras.quantize_scope(),
        tfmot.clustering.keras.cluster_scope(),
        tfmot.sparsity.keras.prune_scope(),
    ):
        return tf.keras.models.load_model(model_path)


def export_model(model_path: str, config):
    """
    Export a saved model with its preprocessing for the Triton server.
    Input: uint8 RGB images that have the model input size. Output: class scores.
    """
    # the model in memory can have one copy of the weights per GPU, the saved model has one copy
    model = load_model(model_path)

    @tf.function(
        input_signature=[
            tf.TensorSpec((None, *config.model.args.input_shape), tf.uint8)
        ]
    )
    def serve(input_images):
        x = tf.cast(input_images, tf.float32)
        x = config.model.parent_module.preprocess_input(x)
        return {"predictions": model(x, training=False)}

    # Triton reads MODEL_NAME/VERSION/model.savedmodel
    export_path = osp.join(config.models_dir, "served_model", "1", "model.savedmodel")
    module = tf.Module()
    module.model_variables = model.variables
    tf.saved_model.save(module, export_path, signatures=serve)
    config.logger.info(f"Exported the served model to {export_path}")


def get_flops(tf_model_path: str, config) -> float:
    """
    Calculate FLOPS [GFLOPs] for a tf.keras.Model or tf.keras.Sequential model
    in inference mode. It uses tf.compat.v1.profiler under the hood.
    """
    # if not hasattr(model, "model"):
    #     raise wandb.Error("self.model must be set before using this method.")
    model = load_model(tf_model_path)
    if not isinstance(model, (tf.keras.models.Sequential, tf.keras.models.Model)):
        raise ValueError(
            "Calculating FLOPS is only supported for "
            "`tf.keras.Model` and `tf.keras.Sequential` instances."
        )

    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2_as_graph,
    )

    model_inputs = tf.ones([1, 1, *config.model.args.input_shape], tf.float32)
    # Compute FLOPs for one sample
    batch_size = 1
    inputs = [
        tf.TensorSpec([batch_size] + inp.shape[1:], inp.dtype) for inp in model_inputs
    ]

    # convert tf.keras model into frozen graph to count FLOPs about operations used at inference
    real_model = tf.function(model).get_concrete_function(inputs)
    frozen_func, _ = convert_variables_to_constants_v2_as_graph(real_model)

    # Calculate FLOPs with tf.profiler
    run_meta = tf.compat.v1.RunMetadata()
    opts = (
        tf.compat.v1.profiler.ProfileOptionBuilder(
            tf.compat.v1.profiler.ProfileOptionBuilder().float_operation()
        )
        .with_empty_output()
        .build()
    )

    flops = tf.compat.v1.profiler.profile(
        graph=frozen_func.graph, run_meta=run_meta, cmd="scope", options=opts
    )

    tf.compat.v1.reset_default_graph()

    # convert to GFLOPs
    return (flops.total_float_ops / 1e9) / 2


def print_flops_n_train_tm(config, model, model_savepath, train_time):
    day = train_time // (24 * 3600)
    train_time = train_time % (24 * 3600)
    hour = train_time // 3600
    train_time %= 3600
    mins = train_time // 60
    train_time %= 60
    secs = train_time

    config.logger.info(f"Printing stats for model at {model_savepath}")
    config.logger.info(f"\tTotal Flops : {get_flops(model_savepath, config)} GFLOPs")
    config.logger.info(f"\tTraining Time: {day}:{hour}:{mins}:{secs} (d:h:m:s)")
    config.logger.info(f"\tTotal Parameters: {model.count_params()}")


def save_model(model, train_time, config):
    # savepath for retraining and inference model
    retrain_path = infer_path = config.models_dir

    # tf.lite.OpsSet.SELECT_TF_OPS
    # Add the above line to to make lite models support tf ops. Binary size will increase.
    during_train_qnt = config["optimization"]["quantize"][
        "during_training_quantization"
    ]
    post_train_qtn = config["optimization"]["quantize"]["post_training_quantization"]
    qtn_layers = config["optimization"]["quantize"]["quantize_layers"]
    use_clustering = config["optimization"]["cluster"]["use_clustering"]
    cluster_layers = config["optimization"]["cluster"]["cluster_layers"]
    prune_layers = config["optimization"]["prune"]["prune_layers"]

    if during_train_qnt or qtn_layers:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        model1 = converter.convert()
        with open(osp.join(config.models_dir, "qa.tflite"), "wb") as f:
            f.write(model1)
        retrain_path = osp.join(retrain_path, "qa_retrain_model")
        infer_path = osp.join(infer_path, "qa_infer_model")
        tf.keras.models.save_model(model, retrain_path, include_optimizer=True)
        tf.keras.models.save_model(model, infer_path, include_optimizer=False)
        print_flops_n_train_tm(config, model, infer_path, train_time)
        export_model(infer_path, config)
    elif post_train_qtn:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = partial(repr_data_gen, config=config)
        # Option 1
        # converter.target_spec.supported_types = [tf.float16]
        # Option 2
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
        model1 = converter.convert()
        with open(osp.join(config.models_dir, "ptq.tflite"), "wb") as f:
            f.write(model1)
    elif use_clustering or cluster_layers:
        infer_path = osp.join(infer_path, "cluster_infer_model")
        retrain_path = osp.join(retrain_path, "cluster_retrain_model")

        tf.keras.models.save_model(model, retrain_path, include_optimizer=True)
        model = tfmot.clustering.keras.strip_clustering(model)
        tf.keras.models.save_model(model, infer_path, include_optimizer=False)
        print_flops_n_train_tm(config, model, infer_path, train_time)
        export_model(infer_path, config)

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        model1 = converter.convert()
        with open(osp.join(config.models_dir, "cluster.tflite"), "wb") as f:
            f.write(model1)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = partial(repr_data_gen, config=config)
        # Option 1
        # converter.target_spec.supported_types = [tf.float16]
        # Option 2
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
        model1 = converter.convert()
        with open(osp.join(config.models_dir, "cluster_ptq.tflite"), "wb") as f:
            f.write(model1)
    elif prune_layers:
        infer_path = osp.join(infer_path, "prune_infer_model")
        retrain_path = osp.join(retrain_path, "prune_retrain_model")

        tf.keras.models.save_model(model, retrain_path, include_optimizer=True)
        model = tfmot.sparsity.keras.strip_pruning(model)
        tf.keras.models.save_model(model, infer_path, include_optimizer=False)
        print_flops_n_train_tm(config, model, infer_path, train_time)
        export_model(infer_path, config)

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        model1 = converter.convert()
        with open(osp.join(config.models_dir, "prune.tflite"), "wb") as f:
            f.write(model1)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = partial(repr_data_gen, config=config)
        # Option 1
        # converter.target_spec.supported_types = [tf.float16]
        # Option 2
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
        model1 = converter.convert()
        with open(osp.join(config.models_dir, "prune_ptq.tflite"), "wb") as f:
            f.write(model1)
    else:
        infer_path = osp.join(infer_path, "infer_model")
        retrain_path = osp.join(retrain_path, "retrain_model")
        # save in savedmodel format
        tf.keras.models.save_model(model, retrain_path, include_optimizer=True)
        tf.keras.models.save_model(model, infer_path, include_optimizer=False)
        print_flops_n_train_tm(config, model, infer_path, train_time)
        export_model(infer_path, config)
