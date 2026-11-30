# Requirements: Context decoder (component 6)

## Introduction
Pick the best-reading sentence from the word lattice and score every word, so a person
knows which words to check. Source: FR-5, FR-8, QR-3, QR-4, QR-5; properties 3, 5, 7.

## Requirement 1: Best sentence
**User story:** As a reader of an old letter, I want the sentence that makes sense, so that "Please ___ to me soon" reads "write".

#### Acceptance criteria
1. WHEN a line's lattice is decoded THE SYSTEM SHALL return the path with the highest combined reader, lookup, checker and language-model score that beam search finds, and no single-word change SHALL beat it. (FR-5)
2. THE SYSTEM SHALL output only words that appear in that position's candidate list, or mark the word as unknown `[?]`. (closed output, property 3)
3. WHEN the same lattice is decoded twice THE SYSTEM SHALL return the same result.
4. THE SYSTEM SHALL score sentences with a language model that runs locally, so private pages never leave the machine. (QR-5)
5. WHEN a page of about 100 outlines is read THE SYSTEM SHALL finish in under 60 seconds on a laptop CPU. (QR-4)

## Requirement 2: Confidence and alternatives
#### Acceptance criteria
1. THE SYSTEM SHALL give every word a margin: the best sentence's score minus the best score with a different word in that position.
2. WHEN one word's margin is smaller than another's THE SYSTEM SHALL shade it at least as doubtful. (honest shading)
3. WHEN a word's margin is below the doubt threshold THE SYSTEM SHALL mark it as uncertain. (QR-3, property 7)
4. THE SYSTEM SHALL return every alternative with its sentence score, probability and the stages that suggested it. (FR-7)

## Requirement 3: Corrections
#### Acceptance criteria
1. WHEN a user pins a correction and decoding reruns THE SYSTEM SHALL keep the pinned word in every later re-decode. (FR-8, property 5)
2. WHEN the pinned word is not among the candidates THE SYSTEM SHALL still use it and record it as a user fix.
3. WHEN a word is pinned THE SYSTEM SHALL re-decode only that line, so the fix feels instant.
