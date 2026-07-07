import 'package:shared_preferences/shared_preferences.dart';
import '../models/scan_record.dart';

/// Local persistence for saved scans. Backed by SharedPreferences (single
/// JSON-encoded list) — enough for an offline field app without pulling in
/// a full database for what is, at most, a few thousand records.
class HistoryService {
  HistoryService._();
  static final HistoryService instance = HistoryService._();

  static const _key = 'weedsense.scan_history';

  Future<List<ScanRecord>> loadAll() async {
    final prefs = await SharedPreferences.getInstance();
    final raw = prefs.getString(_key);
    if (raw == null || raw.isEmpty) return [];
    try {
      final records = ScanRecord.decodeList(raw);
      records.sort((a, b) => b.timestamp.compareTo(a.timestamp));
      return records;
    } catch (_) {
      return [];
    }
  }

  Future<void> add(ScanRecord record) async {
    final prefs = await SharedPreferences.getInstance();
    final existing = await loadAll();
    existing.insert(0, record);
    await prefs.setString(_key, ScanRecord.encodeList(existing));
  }

  Future<void> delete(String id) async {
    final prefs = await SharedPreferences.getInstance();
    final existing = await loadAll();
    existing.removeWhere((r) => r.id == id);
    await prefs.setString(_key, ScanRecord.encodeList(existing));
  }
}
