# Requirements: Candidate lookup (component 5)

## Introduction
Turn each Grascii spelling guessed by the reader into the English words it could be,
using the MIT Grascii dictionaries. Replaces the earlier hand-written "gregg-rules"
engine (architecture doc: frees about two days). Source: FR-4, property 1 and 2.

## Requirement 1: Stroke spelling to English words
**User story:** As the decoder, I want every English word an outline could be, so that context can choose between them.

#### Acceptance criteria
1. WHEN any dictionary word's Grascii is searched THE SYSTEM SHALL include that word in the candidates. (round trip, FR-4)
2. WHEN the same guesses are looked up twice THE SYSTEM SHALL return the same candidates in the same order.
3. WHEN the reader gives up to 5 guesses THE SYSTEM SHALL return at most 10 candidates, best first, with no duplicate words.
4. WHEN a guess matches a dictionary spelling exactly THE SYSTEM SHALL not penalize it; WHEN it matches only at uncertainty 1–2 THE SYSTEM SHALL lower its score by the edit distance between the spellings.
5. WHEN a guess cannot be parsed as Grascii THE SYSTEM SHALL return no candidates for it instead of failing.
6. THE SYSTEM SHALL record for every candidate which reader guess and which dictionary spelling produced it. (FR-7)

## Requirement 2: Phrases
#### Acceptance criteria
1. WHEN a guess matches a phrase outline from the 1924 phrase book THE SYSTEM SHALL offer the whole phrase (e.g. "write me") as one candidate.

## Requirement 3: Shared outlines (agent tooling)
#### Acceptance criteria
1. WHEN asked for a word THE SYSTEM SHALL list every dictionary word written with the same outline. (FR-4, served by the Grascii MCP server)
