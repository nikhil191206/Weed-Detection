import 'dart:io';
import 'package:flutter/material.dart';
import '../models/scan_record.dart';
import '../services/history_service.dart';
import '../theme/app_theme.dart';
import '../widgets/glass_card.dart';
import '../widgets/tap_scale.dart';
import 'results_screen.dart';

class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  late Future<List<ScanRecord>> _future;

  @override
  void initState() {
    super.initState();
    _future = HistoryService.instance.loadAll();
  }

  void _reload() => setState(() => _future = HistoryService.instance.loadAll());

  @override
  Widget build(BuildContext context) {
    final topSafeInset = MediaQuery.of(context).viewPadding.top.clamp(16.0, 60.0);
    return Scaffold(
      backgroundColor: AppColors.canvas,
      body: Column(
        children: [
          SizedBox(height: topSafeInset),
          _buildHeader(context),
          Expanded(
            child: FutureBuilder<List<ScanRecord>>(
              future: _future,
              builder: (context, snapshot) {
                if (!snapshot.hasData) {
                  return const Center(child: CircularProgressIndicator(color: AppColors.secondary));
                }
                final records = snapshot.data!;
                if (records.isEmpty) {
                  return _buildEmptyState();
                }
                return GridView.builder(
                  padding: const EdgeInsets.fromLTRB(16, 4, 16, 24),
                  gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
                    crossAxisCount: 2,
                    mainAxisSpacing: 12,
                    crossAxisSpacing: 12,
                    childAspectRatio: 0.82,
                  ),
                  itemCount: records.length,
                  itemBuilder: (context, i) => _HistoryCard(
                    record: records[i],
                    onOpened: _reload,
                  ),
                );
              },
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildEmptyState() {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.history_rounded, size: 40, color: AppColors.inkSoft.withValues(alpha: 0.6)),
            const SizedBox(height: 12),
            Text(
              'No scans yet',
              style: AppTextStyles.h3.copyWith(fontSize: 16),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 6),
            Text(
              'Scans you save will show up here.',
              style: AppTextStyles.bodySecondary,
              textAlign: TextAlign.center,
            ),
          ],
        ),
      ),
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
              Text('History', style: AppTextStyles.h3),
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
}

class _HistoryCard extends StatelessWidget {
  final ScanRecord record;
  final VoidCallback onOpened;
  const _HistoryCard({required this.record, required this.onOpened});

  @override
  Widget build(BuildContext context) {
    return TapScale(
      onTap: () async {
        await Navigator.of(context)
            .push(MaterialPageRoute(builder: (_) => ResultsScreen(record: record)));
        onOpened();
      },
      child: GlassCard(
        padding: const EdgeInsets.all(8),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Expanded(
              child: ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.file(
                  File(record.imagePath),
                  width: double.infinity,
                  fit: BoxFit.cover,
                  errorBuilder: (_, _, _) => Container(
                    color: AppColors.canvasLine,
                    alignment: Alignment.center,
                    child: const Icon(Icons.image_not_supported_rounded, color: AppColors.inkSoft),
                  ),
                ),
              ),
            ),
            const SizedBox(height: 8),
            Text(record.species,
                style: AppTextStyles.h3.copyWith(fontSize: 13), overflow: TextOverflow.ellipsis),
            const SizedBox(height: 2),
            Text(
              '${(record.confidence * 100).round()}% · ${_relativeTime(record.timestamp)}',
              style: AppTextStyles.bodySecondary.copyWith(fontSize: 10.5),
              overflow: TextOverflow.ellipsis,
            ),
          ],
        ),
      ),
    );
  }
}

String _relativeTime(DateTime t) {
  final diff = DateTime.now().difference(t);
  if (diff.inMinutes < 1) return 'just now';
  if (diff.inHours < 1) return '${diff.inMinutes}m ago';
  if (diff.inDays < 1) return '${diff.inHours}h ago';
  if (diff.inDays < 7) return '${diff.inDays}d ago';
  return '${t.day.toString().padLeft(2, '0')}/${t.month.toString().padLeft(2, '0')}';
}
