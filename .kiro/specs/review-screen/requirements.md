# Requirements: Review screen and API (components 1, 2, 9)

## Introduction
The web page people use: upload a page, read the English, fix only the shaded words,
download the text. Source: FR-1, FR-6, FR-7, FR-8, FR-9, FR-10; user journey (5 steps,
1 fix loop); "séance" styling, kept readable.

## Requirement 1: Upload and read
#### Acceptance criteria
1. WHEN a user chooses an image THE SYSTEM SHALL send it to `POST /read` and show progress until the transcript returns. (FR-1)
2. THE SYSTEM SHALL show the page with a box on every outline beside the transcript. (FR-6)
3. THE SYSTEM SHALL offer a demo page that reads without an upload, labelled as a demo.

## Requirement 2: Honest shading
#### Acceptance criteria
1. THE SYSTEM SHALL shade every word by confidence, and SHALL visibly mark every doubtful word. (FR-6, QR-3)
2. WHEN the user hovers or focuses a word THE SYSTEM SHALL highlight its box on the page.
3. THE SYSTEM SHALL mark words the checker voted on.

## Requirement 3: Fix loop
#### Acceptance criteria
1. WHEN the user clicks a word THE SYSTEM SHALL show its alternatives with probabilities and which stage suggested each. (FR-7)
2. WHEN the user picks an alternative or types a word THE SYSTEM SHALL pin it, send that line to `POST /fix`, and update the neighbours. (FR-8)
3. THE SYSTEM SHALL keep pinned words visibly marked as fixed by the user.

## Requirement 4: Save
#### Acceptance criteria
1. THE SYSTEM SHALL let the user copy the transcript and download it as a .txt file. (FR-9)
2. WHERE the browser supports speech synthesis THE SYSTEM SHALL read the transcript aloud. (FR-10, Could)

## Requirement 5: Accessibility and style
#### Acceptance criteria
1. THE SYSTEM SHALL keep body text contrast at WCAG AA in the séance theme, and SHALL not rely on colour alone to mark doubt (an underline marks doubtful words too).
2. THE SYSTEM SHALL be usable with the keyboard alone (words are buttons).
