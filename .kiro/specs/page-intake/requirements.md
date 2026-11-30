# Requirements: Page intake (component 3)

## Introduction
Turn an uploaded photo or scan of a printed Gregg page into lines and single-outline
word boxes, so each outline can be read on its own. Source: project doc FR-1, FR-2;
architecture doc Option A stage 1.

## Requirement 1: Accept a page
**User story:** As a family member with a shorthand page, I want to upload a photo or scan, so that the app can read it.

#### Acceptance criteria
1. WHEN a user uploads a PNG or JPEG up to 15 MB THE SYSTEM SHALL decode it as a grayscale page. (FR-1)
2. WHEN the upload cannot be decoded as an image THE SYSTEM SHALL reject it with a clear message and HTTP 400.
3. WHEN the upload is larger than 15 MB THE SYSTEM SHALL reject it with HTTP 413.

## Requirement 2: Straighten and cut
**User story:** As a user, I want each shorthand outline boxed, so that I can see what was read.

#### Acceptance criteria
1. WHEN a page is tilted by up to 5 degrees and holds enough text to judge THE SYSTEM SHALL straighten it to within 0.5 degrees.
2. WHEN a page that is already straight is deskewed again THE SYSTEM SHALL leave the word boxes unchanged. (stable intake)
3. WHEN a page is segmented THE SYSTEM SHALL assign every ink pixel to exactly one outline box. (FR-2, property 6)
4. THE SYSTEM SHALL return lines top to bottom and words left to right, each with a bounding box. (FR-2)
5. WHEN a gap inside a line is narrower than the word-gap threshold THE SYSTEM SHALL keep both sides in one outline (disjoined strokes, vowel marks).
6. WHEN a page has no ink THE SYSTEM SHALL return no lines.
