import 'package:flutter/material.dart';
import '../models/scan_record.dart';
import '../services/history_service.dart';
import '../theme/app_theme.dart';
import '../widgets/glass_card.dart';
import '../widgets/tap_scale.dart';

class SummaryScreen extends StatefulWidget {
  const SummaryScreen({super.key});

  @override
  State<SummaryScreen> createState() => _SummaryScreenState();
}

class _SummaryScreenState extends State<SummaryScreen> {
  late Future<List<ScanRecord>> _future;

  @override
  void initState() {
    super.initState();
    _future = HistoryService.instance.loadAll();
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
                return _buildSummary(records);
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
            Icon(Icons.bar_chart_rounded, size: 40, color: AppColors.inkSoft.withValues(alpha: 0.6)),
            const SizedBox(height: 12),
            Text('No findings yet', style: AppTextStyles.h3.copyWith(fontSize: 16)),
            const SizedBox(height: 6),
            Text(
              'Save a few scans and a species breakdown will appear here.',
              style: AppTextStyles.bodySecondary,
              textAlign: TextAlign.center,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSummary(List<ScanRecord> records) {
    final counts = <String, int>{};
    var confidenceSum = 0.0;
    var highRiskCount = 0;
    for (final r in records) {
      counts[r.species] = (counts[r.species] ?? 0) + 1;
      confidenceSum += r.confidence;
      if (r.riskLevel == 'high') highRiskCount++;
    }
    final sortedSpecies = counts.entries.toList()..sort((a, b) => b.value.compareTo(a.value));
    final avgConfidence = confidenceSum / records.length;
    final oldest = records.map((r) => r.timestamp).reduce((a, b) => a.isBefore(b) ? a : b);
    final newest = records.map((r) => r.timestamp).reduce((a, b) => a.isAfter(b) ? a : b);
    final maxCount = sortedSpecies.first.value;

    return SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(16, 4, 16, 24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          GridView.count(
            crossAxisCount: 2,
            shrinkWrap: true,
            physics: const NeverScrollableScrollPhysics(),
            mainAxisSpacing: 12,
            crossAxisSpacing: 12,
            childAspectRatio: 1.7,
            children: [
              _statCard('Total scans', '${records.length}'),
              _statCard('Species found', '${counts.length}'),
              _statCard('Avg. confidence', '${(avgConfidence * 100).round()}%'),
              _statCard('High-risk finds', '$highRiskCount'),
            ],
          ),
          const SizedBox(height: 20),
          Text('Species breakdown', style: AppTextStyles.h3.copyWith(fontSize: 15)),
          const SizedBox(height: 4),
          Text(
            _dateRangeLabel(oldest, newest),
            style: AppTextStyles.bodySecondary.copyWith(fontSize: 11),
          ),
          const SizedBox(height: 12),
          ...sortedSpecies.map((e) => Padding(
                padding: const EdgeInsets.only(bottom: 10),
                child: _speciesBar(e.key, e.value, records.length, maxCount),
              )),
        ],
      ),
    );
  }

  Widget _statCard(String label, String value) {
    return GlassCard(
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(value, style: AppTextStyles.mono.copyWith(fontSize: 22)),
          const SizedBox(height: 4),
          Text(label, style: AppTextStyles.bodySecondary.copyWith(fontSize: 12)),
        ],
      ),
    );
  }

  Widget _speciesBar(String species, int count, int total, int maxCount) {
    final fraction = count / maxCount;
    final pctOfTotal = (count / total * 100).round();
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: Colors.white,
        border: Border.all(color: AppColors.canvasLine),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Expanded(
                child: Text(species,
                    style: AppTextStyles.body.copyWith(fontWeight: FontWeight.w600, fontSize: 13),
                    overflow: TextOverflow.ellipsis),
              ),
              Text('$count · $pctOfTotal%',
                  style: AppTextStyles.mono.copyWith(fontSize: 12, color: AppColors.inkSoft)),
            ],
          ),
          const SizedBox(height: 6),
          ClipRRect(
            borderRadius: BorderRadius.circular(999),
            child: LinearProgressIndicator(
              value: fraction,
              minHeight: 6,
              backgroundColor: AppColors.canvasLine,
              valueColor: const AlwaysStoppedAnimation(AppColors.primary),
            ),
          ),
        ],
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
              Text('Findings Summary', style: AppTextStyles.h3.copyWith(fontSize: 18)),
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

String _dateRangeLabel(DateTime oldest, DateTime newest) {
  String fmt(DateTime t) =>
      '${t.day.toString().padLeft(2, '0')}/${t.month.toString().padLeft(2, '0')}/${t.year}';
  if (fmt(oldest) == fmt(newest)) return 'All from ${fmt(oldest)}';
  return '${fmt(oldest)} – ${fmt(newest)}';
}
