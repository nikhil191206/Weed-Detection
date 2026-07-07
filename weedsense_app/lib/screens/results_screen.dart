import 'dart:io';
import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import '../models/detection.dart';
import '../models/scan_record.dart';
import '../services/history_service.dart';
import '../services/inference_service.dart';
import '../theme/app_theme.dart';
import '../widgets/glass_card.dart';
import '../widgets/neumorphic_button.dart';
import '../widgets/tap_scale.dart';

/// Shows detection output for a scan. Two modes:
///  - [imagePath] set: a freshly captured/picked frame — runs the real
///    RT-DETR ONNX model on-device, then offers Save/Re-capture.
///  - [record] set: an existing saved scan opened from History — read-only,
///    reconstructed instantly from what was actually detected and saved.
class ResultsScreen extends StatefulWidget {
  final String? imagePath;
  final ScanRecord? record;

  const ResultsScreen({super.key, this.imagePath, this.record})
      : assert(imagePath != null || record != null, 'Provide imagePath or record');

  @override
  State<ResultsScreen> createState() => _ResultsScreenState();
}

class _ResultsScreenState extends State<ResultsScreen> {
  late final bool _isNewCapture = widget.record == null;
  Detection? _detection;
  String? _inferenceError;
  bool _saving = false;

  @override
  void initState() {
    super.initState();
    final record = widget.record;
    if (record != null) {
      _detection = Detection(
        species: record.species,
        confidence: record.confidence,
        coverage: record.coverage,
        treatment: record.treatment,
        growthStage: record.growthStage,
        riskLevel: record.riskLevel,
      );
    } else {
      _runInference();
    }
  }

  Future<void> _runInference() async {
    try {
      final result = await InferenceService.instance.detect(File(widget.imagePath!));
      if (!mounted) return;
      setState(() => _detection = result);
    } catch (e) {
      if (!mounted) return;
      setState(() => _inferenceError = 'On-device detection failed: $e');
    }
  }

  String get _imagePath => widget.record?.imagePath ?? widget.imagePath!;

  Future<void> _saveScan() async {
    final detection = _detection;
    if (_saving || detection == null) return;
    setState(() => _saving = true);
    try {
      final docsDir = await getApplicationDocumentsDirectory();
      final scansDir = Directory('${docsDir.path}/scans');
      await scansDir.create(recursive: true);

      final ext = _imagePath.contains('.') ? _imagePath.split('.').last : 'jpg';
      final id = DateTime.now().millisecondsSinceEpoch.toString();
      final savedPath = '${scansDir.path}/scan_$id.$ext';
      await File(_imagePath).copy(savedPath);

      final record = ScanRecord(
        id: id,
        imagePath: savedPath,
        species: detection.species,
        confidence: detection.confidence,
        coverage: detection.coverage,
        treatment: detection.treatment,
        growthStage: detection.growthStage,
        riskLevel: detection.riskLevel,
        timestamp: DateTime.now(),
      );
      await HistoryService.instance.add(record);

      if (!mounted) return;
      Navigator.of(context).popUntil((r) => r.isFirst);
    } catch (e) {
      if (!mounted) return;
      setState(() => _saving = false);
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Could not save scan: $e')));
    }
  }

  @override
  Widget build(BuildContext context) {
    final topSafeInset = MediaQuery.of(context).viewPadding.top.clamp(16.0, 60.0);

    return Scaffold(
      backgroundColor: AppColors.canvas,
      body: Column(
        children: [
          SizedBox(height: topSafeInset),
          _buildHeader(context),
          Expanded(child: _buildBody()),
        ],
      ),
    );
  }

  Widget _buildBody() {
    if (_inferenceError != null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.error_outline_rounded, color: AppColors.warn, size: 36),
              const SizedBox(height: 12),
              Text(_inferenceError!, style: AppTextStyles.bodySecondary, textAlign: TextAlign.center),
              const SizedBox(height: 16),
              NeumorphicButton(
                onPressed: () {
                  setState(() => _inferenceError = null);
                  _runInference();
                },
                child: const Text('Retry'),
              ),
            ],
          ),
        ),
      );
    }

    final d = _detection;
    if (d == null) {
      return const Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            CircularProgressIndicator(color: AppColors.secondary),
            SizedBox(height: 16),
            Text('Running RT-DETR on-device…', style: TextStyle(color: AppColors.inkSoft)),
          ],
        ),
      );
    }

    final riskLabel = switch (d.riskLevel) {
      'high' => 'ACT NOW',
      'moderate' => 'ACT SOON',
      _ => 'LOW RISK',
    };
    final riskColor = switch (d.riskLevel) {
      'high' => AppColors.warn,
      'moderate' => AppColors.warn,
      _ => AppColors.good,
    };

    return Column(
      children: [
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                ClipRRect(
                  borderRadius: BorderRadius.circular(16),
                  child: Image.file(
                    File(_imagePath),
                    height: 160,
                    width: double.infinity,
                    fit: BoxFit.cover,
                    errorBuilder: (_, _, _) => Container(
                      height: 160,
                      color: AppColors.canvasLine,
                      alignment: Alignment.center,
                      child: const Icon(Icons.image_not_supported_rounded, color: AppColors.inkSoft),
                    ),
                  ),
                ),
                const SizedBox(height: 16),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(d.species, style: AppTextStyles.h3),
                        Text(
                          widget.record != null
                              ? _formatTimestamp(widget.record!.timestamp)
                              : 'NEW SCAN',
                          style: AppTextStyles.mono.copyWith(fontSize: 10, color: AppColors.inkSoft),
                        ),
                      ],
                    ),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                      decoration: BoxDecoration(
                        color: riskColor.withValues(alpha: 0.18),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(riskLabel,
                          style: TextStyle(
                              color: riskColor, fontSize: 10, fontWeight: FontWeight.w800)),
                    ),
                  ],
                ),
                const SizedBox(height: 16),
                Row(
                  children: [
                    Expanded(child: _gauge('Confidence', d.confidence)),
                    const SizedBox(width: 10),
                    Expanded(child: _gauge('Coverage', d.coverage)),
                  ],
                ),
                const SizedBox(height: 12),
                _findingRow('Treatment', d.treatment),
                const SizedBox(height: 8),
                _findingRow('Growth stage', d.growthStage),
              ],
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
          child: _isNewCapture
              ? Row(
                  children: [
                    Expanded(
                      child: TapScale(
                        onTap: () => Navigator.of(context).pop(),
                        child: Container(
                          height: 46,
                          alignment: Alignment.center,
                          decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(color: AppColors.primaryDeep, width: 1.5),
                          ),
                          child: Text('Re-capture',
                              style: AppTextStyles.body.copyWith(
                                  fontWeight: FontWeight.w700, color: AppColors.secondaryDeep)),
                        ),
                      ),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: NeumorphicButton(
                        onPressed: _saving ? null : _saveScan,
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        child: Center(
                          child: _saving
                              ? const SizedBox(
                                  width: 18,
                                  height: 18,
                                  child: CircularProgressIndicator(
                                      strokeWidth: 2, color: AppColors.secondaryDeep),
                                )
                              : const Text('Save scan'),
                        ),
                      ),
                    ),
                  ],
                )
              : NeumorphicButton(
                  onPressed: () => Navigator.of(context).pop(),
                  padding: const EdgeInsets.symmetric(vertical: 12),
                  child: const Center(child: Text('Close')),
                ),
        ),
      ],
    );
  }

  Widget _buildHeader(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(18, 8, 18, 10),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Row(
            children: [
              Container(
                width: 8,
                height: 8,
                decoration: const BoxDecoration(color: AppColors.primary, shape: BoxShape.circle),
              ),
              const SizedBox(width: 8),
              Text('Result', style: AppTextStyles.h3),
            ],
          ),
          TapScale(
            onTap: () => Navigator.of(context).pop(),
            child: Container(
              width: 34,
              height: 34,
              decoration: BoxDecoration(
                color: AppColors.secondary,
                borderRadius: BorderRadius.circular(10),
              ),
              child: const Icon(Icons.close_rounded, color: Colors.white, size: 18),
            ),
          ),
        ],
      ),
    );
  }

  Widget _gauge(String label, double pct) {
    return GlassCard(
      padding: const EdgeInsets.symmetric(vertical: 14),
      child: Column(
        children: [
          SizedBox(
            width: 64,
            height: 64,
            child: Stack(
              alignment: Alignment.center,
              children: [
                CircularProgressIndicator(
                  value: pct,
                  strokeWidth: 6,
                  backgroundColor: AppColors.secondary.withValues(alpha: 0.14),
                  valueColor: const AlwaysStoppedAnimation(AppColors.secondary),
                ),
                Text('${(pct * 100).round()}%', style: AppTextStyles.mono.copyWith(fontSize: 13)),
              ],
            ),
          ),
          const SizedBox(height: 6),
          Text(label, style: AppTextStyles.bodySecondary.copyWith(fontSize: 11)),
        ],
      ),
    );
  }

  Widget _findingRow(String label, String value) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: Colors.white,
        border: Border.all(color: AppColors.canvasLine),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: AppTextStyles.bodySecondary.copyWith(fontSize: 13)),
          Text(value, style: AppTextStyles.mono.copyWith(fontSize: 13)),
        ],
      ),
    );
  }
}

String _formatTimestamp(DateTime t) {
  final now = DateTime.now();
  final diff = now.difference(t);
  if (diff.inMinutes < 1) return 'JUST NOW';
  if (diff.inHours < 1) return '${diff.inMinutes}M AGO';
  if (diff.inDays < 1) return '${diff.inHours}H AGO';
  if (diff.inDays < 7) return '${diff.inDays}D AGO';
  return '${t.day.toString().padLeft(2, '0')}/${t.month.toString().padLeft(2, '0')}/${t.year}';
}
