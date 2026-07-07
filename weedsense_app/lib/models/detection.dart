/// A single detection result — either from real RT-DETR inference
/// (inference_service.dart) or reconstructed from a saved ScanRecord.
class Detection {
  final String species;
  final double confidence;
  final double coverage; // detected box area / image area, 0-1
  final String treatment;
  final String growthStage;
  final String riskLevel; // 'low' | 'moderate' | 'high'

  const Detection({
    required this.species,
    required this.confidence,
    required this.coverage,
    required this.treatment,
    required this.growthStage,
    required this.riskLevel,
  });
}

const highRiskSpecies = {'PalmerAmaranth', 'Waterhemp', 'Ragweed'};
const moderateRiskSpecies = {
  'Morningglory',
  'Sicklepod',
  'CutleafGroundcherry',
  'SpottedSpurge',
  'PricklySida',
};

String riskLevelFor(String species) {
  if (highRiskSpecies.contains(species)) return 'high';
  if (moderateRiskSpecies.contains(species)) return 'moderate';
  return 'low';
}

/// Standard recommended treatment for the risk tier a species falls into.
String treatmentFor(String riskLevel) => switch (riskLevel) {
      'high' => 'Pre-emergent herbicide — rotate mode of action',
      'moderate' => 'Post-emergent herbicide',
      _ => 'Manual removal recommended',
    };

/// Rough growth-stage estimate from how much of the frame the detected box
/// covers — larger detected area generally means a further-along plant.
String growthStageFor(double coverage) {
  if (coverage < 0.15) return 'Seedling';
  if (coverage < 0.35) return 'Vegetative';
  if (coverage < 0.6) return 'Flowering';
  return 'Mature';
}
