import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;
import 'package:onnxruntime/onnxruntime.dart';
import '../models/detection.dart';

/// Runs the real, trained RT-DETR-L model (exported to ONNX) on a captured
/// photo, entirely on-device via ONNX Runtime Mobile — no network calls.
///
/// Output tensor shape is (1, 300, 19): 300 candidate detections, each with
/// 4 box values (normalized cxcywh) followed by 15 already-sigmoid-activated
/// per-class scores (verified against results/rtdetr/rtdetr_best.onnx —
/// no extra sigmoid needed here).
class InferenceService {
  InferenceService._();
  static final InferenceService instance = InferenceService._();

  // Exact training class order — dataset/final_dataset_v3/data.yaml.
  static const List<String> classNames = [
    'Carpetweed',
    'CutleafGroundcherry',
    'Eclipta',
    'Goosegrass',
    'Morningglory',
    'PalmerAmaranth',
    'PricklySida',
    'Purslane',
    'Ragweed',
    'Sicklepod',
    'SpottedSpurge',
    'Waterhemp',
    'broadleaf_weed',
    'grass',
    'weed',
  ];

  static const _inputSize = 640;
  static const _modelAsset = 'assets/models/rtdetr_best.onnx';

  OrtSession? _session;

  Future<void> _ensureLoaded() async {
    if (_session != null) return;
    OrtEnv.instance.init();
    final assetData = await rootBundle.load(_modelAsset);
    final options = OrtSessionOptions()..setIntraOpNumThreads(4);
    _session = OrtSession.fromBuffer(assetData.buffer.asUint8List(), options);
  }

  /// Runs the model on [imageFile] and returns the single highest-confidence
  /// detection (RT-DETR is query-based — no NMS needed, just take the best).
  Future<Detection> detect(File imageFile) async {
    await _ensureLoaded();

    final bytes = await imageFile.readAsBytes();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw Exception('Could not decode captured image');
    }
    final resized = img.copyResize(decoded, width: _inputSize, height: _inputSize);

    final input = Float32List(3 * _inputSize * _inputSize);
    var i = 0;
    // CHW layout (channel-first) to match the model's (1,3,640,640) input.
    for (var c = 0; c < 3; c++) {
      for (var y = 0; y < _inputSize; y++) {
        for (var x = 0; x < _inputSize; x++) {
          final pixel = resized.getPixel(x, y);
          final value = switch (c) {
            0 => pixel.r,
            1 => pixel.g,
            _ => pixel.b,
          };
          input[i++] = value / 255.0;
        }
      }
    }

    final inputTensor =
        OrtValueTensor.createTensorWithDataList(input, [1, 3, _inputSize, _inputSize]);
    final runOptions = OrtRunOptions();
    final inputName = _session!.inputNames.first;

    late final List<OrtValue?> outputs;
    try {
      outputs = _session!.run(runOptions, {inputName: inputTensor});
    } finally {
      inputTensor.release();
      runOptions.release();
    }

    final outputTensor = outputs.first as OrtValueTensor;
    final raw = outputTensor.value; // nested [1][300][19]
    outputTensor.release();

    final predictions = (raw as List)[0] as List;

    var bestScore = -1.0;
    var bestClass = -1;
    List<double> bestBox = const [0, 0, 0, 0];

    for (final rowDynamic in predictions) {
      final row = rowDynamic as List;
      for (var c = 4; c < row.length; c++) {
        final score = (row[c] as num).toDouble();
        if (score > bestScore) {
          bestScore = score;
          bestClass = c - 4;
          bestBox = [
            (row[0] as num).toDouble(),
            (row[1] as num).toDouble(),
            (row[2] as num).toDouble(),
            (row[3] as num).toDouble(),
          ];
        }
      }
    }

    if (bestClass < 0) {
      throw Exception('Model produced no detections');
    }

    final species = classNames[bestClass];
    final coverage = (bestBox[2] * bestBox[3]).clamp(0.0, 1.0); // w * h, normalized
    final risk = riskLevelFor(species);

    return Detection(
      species: species,
      confidence: bestScore.clamp(0.0, 1.0),
      coverage: coverage,
      treatment: treatmentFor(risk),
      growthStage: growthStageFor(coverage),
      riskLevel: risk,
    );
  }
}
