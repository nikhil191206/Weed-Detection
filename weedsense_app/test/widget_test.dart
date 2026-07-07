import 'package:flutter_test/flutter_test.dart';

import 'package:weedsense_app/main.dart';

void main() {
  testWidgets('Home screen renders WeedSense AI title', (WidgetTester tester) async {
    await tester.pumpWidget(const WeedSenseApp());

    expect(find.text('WeedSense AI'), findsOneWidget);
  });
}
