import {
  useEffect,
  useRef,
  useState,
  type FocusEvent,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
} from 'react';

export interface CommittedRangeSliderProps {
  id: string;
  name?: string;
  label: string;
  helpTip?: string;
  helpTipAriaLabel?: string;
  hint?: ReactNode;
  hintClassName?: string;
  min: number;
  max: number;
  step: number;
  /** Authoritative server value. Syncs when idle and reverts to this when onCommit returns false. */
  value: number;
  /** Key whose change resets draft state immediately (e.g. camera stable_key). */
  resetKey?: string;
  /** Optional normalization/clamping applied to values before display and commit. */
  normalize?: (value: number) => number;
  /** Formats the live draft value inside <output>. */
  formatValue: (value: number) => string;
  disabled?: boolean;
  /** Commits the new value on release/key-up. Return false to revert draft to server value. */
  onCommit: (nextValue: number) => Promise<boolean>;
}

const IDENTITY = (v: number): number => v;

function trySetPointerCapture(target: HTMLInputElement, pointerId: number): void {
  try {
    target.setPointerCapture?.(pointerId);
  } catch {
    // Synthetic or unsupported pointer events may reject capture.
  }
}

function tryReleasePointerCapture(target: HTMLInputElement, pointerId: number): void {
  try {
    if (target.hasPointerCapture?.(pointerId)) {
      target.releasePointerCapture?.(pointerId);
    }
  } catch {
    // Ignore already-released capture.
  }
}

/**
 * Accessible range slider that updates its <output> smoothly during pointer drags,
 * commits once from e.currentTarget.value on pointer-up / key-up / blur, handles
 * pointer capture + pointer cancel cleanly, and reverts draft state to the
 * authoritative server value whenever onCommit returns false.
 */
export function CommittedRangeSlider({
  id,
  name,
  label,
  helpTip,
  helpTipAriaLabel,
  hint,
  hintClassName = 'field-hint mono',
  min,
  max,
  step,
  value,
  resetKey,
  normalize = IDENTITY,
  formatValue,
  disabled = false,
  onCommit,
}: CommittedRangeSliderProps) {
  const normalizedServerValue = normalize(value);
  const [draft, setDraft] = useState<number>(() => normalizedServerValue);
  const draggingRef = useRef(false);
  const serverValueRef = useRef(normalizedServerValue);
  serverValueRef.current = normalizedServerValue;
  const commitSeqRef = useRef(0);

  useEffect(() => {
    if (!draggingRef.current) {
      setDraft(normalizedServerValue);
    }
  }, [resetKey, normalizedServerValue]);

  function commitFromRaw(rawValue: string): void {
    const parsed = Number(rawValue);
    if (!Number.isFinite(parsed)) {
      setDraft(serverValueRef.current);
      return;
    }
    const nextVal = normalize(parsed);
    setDraft(nextVal);
    if (nextVal === serverValueRef.current) {
      return;
    }
    const seq = ++commitSeqRef.current;
    void onCommit(nextVal)
      .then((ok) => {
        if (commitSeqRef.current === seq && !draggingRef.current && !ok) {
          setDraft(serverValueRef.current);
        }
      })
      .catch(() => {
        if (commitSeqRef.current === seq && !draggingRef.current) {
          setDraft(serverValueRef.current);
        }
      });
  }

  function handlePointerDown(e: PointerEvent<HTMLInputElement>): void {
    draggingRef.current = true;
    trySetPointerCapture(e.currentTarget, e.pointerId);
  }

  function handlePointerUp(e: PointerEvent<HTMLInputElement>): void {
    draggingRef.current = false;
    tryReleasePointerCapture(e.currentTarget, e.pointerId);
    commitFromRaw(e.currentTarget.value);
  }

  function handlePointerCancel(e: PointerEvent<HTMLInputElement>): void {
    draggingRef.current = false;
    tryReleasePointerCapture(e.currentTarget, e.pointerId);
    setDraft(serverValueRef.current);
  }

  function handleKeyUp(e: KeyboardEvent<HTMLInputElement>): void {
    commitFromRaw(e.currentTarget.value);
  }

  function handleBlur(e: FocusEvent<HTMLInputElement>): void {
    if (draggingRef.current) {
      draggingRef.current = false;
      commitFromRaw(e.currentTarget.value);
    }
  }

  const displayVal = normalize(draft);

  return (
    <div className="field-group">
      <div className="field-label-group">
        {helpTip !== undefined ? (
          <span className="field-label-group-lead">
            <label htmlFor={id} className="field-label">
              {label}
            </label>
            <span
              className="label-help-tip"
              title={helpTip}
              aria-label={helpTipAriaLabel ?? helpTip}
            >
              ?
            </span>
          </span>
        ) : (
          <label htmlFor={id} className="field-label">
            {label}
          </label>
        )}
        <output htmlFor={id} className="mono">
          {formatValue(displayVal)}
        </output>
      </div>
      <input
        id={id}
        name={name}
        type="range"
        className="field-range"
        min={min}
        max={max}
        step={step}
        value={displayVal}
        disabled={disabled}
        onPointerDown={handlePointerDown}
        onChange={(e) => setDraft(normalize(Number(e.currentTarget.value)))}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerCancel}
        onKeyUp={handleKeyUp}
        onBlur={handleBlur}
      />
      {hint !== undefined && <span className={hintClassName}>{hint}</span>}
    </div>
  );
}
