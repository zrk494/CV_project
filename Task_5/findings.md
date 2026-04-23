# Findings & Decisions

## Requirements
- Create `main.py` as the main orchestrator
- Initialize Perception, Processor, Controller modules
- Run main while loop passing data: perception -> processor -> controller
- Render debug overlay with cv2.imshow
- Handle keyboard: q=quit, space=toggle clutch, b=toggle UI button
- Auto-detect face on startup
- Show FPS, state, clutch status, mouse position on overlay

## Research Findings
- Config class has properties: `.perception`, `.processor`, `.display` and `.get()` for nested keys
- Perception has `.process_frame(frame)` returning PerceptionOutput with `.fps`, `.eyes_center`, `.left_eye_center`, `.right_eye_center`, `.hand_landmarks`, `.gestures`
- Processor has `.process(perception_output, clutch_button)` returning Optional[Command] and `.state_machine.current_state`
- Controller has `.execute(command, state)`
- Command has `.x`, `.y`, `.click` attributes
- ControlState is an Enum with: IDLE, ACTIVE, CLUTCH, CLICK

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Use sys.path.insert for src imports | Matches the existing project structure with src/ as a package |
| Follow the task spec code exactly | The task provides well-structured code snippets ready to implement |
| Place main.py in project root | Consistent with AGENTS.md specification |
| Variable name: `perception_output` instead of `perception` in render function | Avoids confusion with the Perception module instance |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| None | All implementations worked on first attempt |

## Resources
- Config: `c:\Users\26947\Desktop\course_note\SemB\CV_Project\MyCVProject\src\config.py`
- Perception: `c:\Users\26947\Desktop\course_note\SemB\CV_Project\MyCVProject\src\perception.py`
- Processor: `c:\Users\26947\Desktop\course_note\SemB\CV_Project\MyCVProject\src\processor.py`
- Controller: `c:\Users\26947\Desktop\course_note\SemB\CV_Project\MyCVProject\src\controller.py`
- Config: `c:\Users\26947\Desktop\course_note\SemB\CV_Project\MyCVProject\config.json`

## Test Results
| Test | Result |
|------|--------|
| Syntax check (ast.parse) | PASS |
| Import all modules | PASS |
| ControlState enum values | PASS (idle, active, clutch, click) |
| render_debug_overlay function signature | PASS |
| render_debug_overlay with all states | PASS (idle, active, clutch, click) |
| render_debug_overlay with None command | PASS |
| render_debug_overlay with UI button toggle | PASS |

## Visual/Browser Findings
- None - this is a code implementation task without visual research
