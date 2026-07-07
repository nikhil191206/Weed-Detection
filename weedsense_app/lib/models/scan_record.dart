import 'dart:convert';

/// One saved detection — persisted locally so History and Findings Summary
/// have real data to read instead of placeholders.
class ScanRecord {
  final String id;
  final String imagePath;
  final String species;
  final double confidence; // 0-1
  final double coverage; // 0-1
  final String treatment;
  final String growthStage;
  final String riskLevel; // 'low' | 'moderate' | 'high'
  final DateTime timestamp;

  const ScanRecord({
    required this.id,
    required this.imagePath,
    required this.species,
    required this.confidence,
    required this.coverage,
    required this.treatment,
    required this.growthStage,
    required this.riskLevel,
    required this.timestamp,
  });

  Map<String, dynamic> toJson() => {
        'id': id,
        'imagePath': imagePath,
        'species': species,
        'confidence': confidence,
        'coverage': coverage,
        'treatment': treatment,
        'growthStage': growthStage,
        'riskLevel': riskLevel,
        'timestamp': timestamp.toIso8601String(),
      };

  factory ScanRecord.fromJson(Map<String, dynamic> json) => ScanRecord(
        id: json['id'] as String,
        imagePath: json['imagePath'] as String,
        species: json['species'] as String,
        confidence: (json['confidence'] as num).toDouble(),
        coverage: (json['coverage'] as num).toDouble(),
        treatment: json['treatment'] as String,
        growthStage: json['growthStage'] as String,
        riskLevel: json['riskLevel'] as String,
        timestamp: DateTime.parse(json['timestamp'] as String),
      );

  static String encodeList(List<ScanRecord> records) =>
      jsonEncode(records.map((r) => r.toJson()).toList());

  static List<ScanRecord> decodeList(String raw) {
    final decoded = jsonDecode(raw) as List<dynamic>;
    return decoded.map((e) => ScanRecord.fromJson(e as Map<String, dynamic>)).toList();
  }
}
