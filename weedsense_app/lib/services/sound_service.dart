import 'package:audioplayers/audioplayers.dart';

/// Plays the shared button-press sound effect. One player instance is
/// reused so rapid taps don't pile up new players.
class SoundService {
  SoundService._();
  static final SoundService instance = SoundService._();

  final AudioPlayer _player = AudioPlayer();

  Future<void> playButtonPress() async {
    try {
      await _player.stop();
      await _player.play(AssetSource('sounds/button_press.mp3'), volume: 0.6);
    } catch (_) {
      // Sound is a nice-to-have; never let playback errors break navigation.
    }
  }
}
