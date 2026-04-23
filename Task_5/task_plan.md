# Task Plan: Task 5 - Main Orchestrator with Integration and Debug Interface

## Goal
Create `main.py` that integrates all three modules (Perception, Processor, Controller), runs the main loop, passes data between them, and renders a debug overlay with cv2.imshow.

## Current Phase
Phase 5

## Phases

### Phase 1: Requirements & Discovery
- [x] Understand user intent
- [x] Identify constraints and requirements
- [x] Document findings in findings.md
- **Status:** complete

### Phase 2: Examine Existing Modules
- [x] Read config.py to understand Config class interface
- [x] Read perception.py to understand Perception class and PerceptionOutput
- [x] Read processor.py to understand Processor, Command, ControlState types
- [x] Read controller.py to understand Controller.execute() signature
- [x] Read config.json to understand configuration structure
- **Status:** complete

### Phase 3: Implementation
- [x] Create main.py with module initialization
- [x] Implement main loop (while True)
- [x] Implement render_debug_overlay function
- [x] Handle keyboard input (q=quit, space=clutch, b=toggle button)
- **Status:** complete

### Phase 4: Testing & Verification
- [x] Verify main.py runs without import errors
- [x] Verify syntax is valid (ast.parse)
- [x] Verify render_debug_overlay works with all ControlState values
- [x] Verify render_debug_overlay handles None command
- [x] Test keyboard shortcuts logic (verified in code)
- **Status:** complete

### Phase 5: Delivery
- [ ] Git commit
- [ ] Self-review
- [ ] Report status
- **Status:** in_progress

## Key Questions
1. Does main.py need to handle the clutch initialization calibration? - No, calibration is handled separately.
2. How does the render function access perception.fps? - Through PerceptionOutput.fps attribute.

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Follow task specification exactly | The task provides detailed code snippets to implement |
| Place main.py in project root | Consistent with AGENTS.md which says main.py is the orchestrator |
| Use sys.path manipulation for src imports | Simple approach matching the project structure |
| Variable name: `perception_output` instead of `perception` in render function | Avoids confusion with the Perception module instance |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| None | N/A | No errors encountered |

## Notes
- main.py is the ONLY place where the three modules interact (per AGENTS.md)
- pyautogui.FAILSAFE = True is already set in controller.py
- The debug window uses cv2.imshow for visual feedback
- All tests passed successfully
