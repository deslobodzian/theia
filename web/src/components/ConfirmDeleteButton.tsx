import {useState} from 'react';
import {IconTrash} from './Icons';

interface ConfirmDeleteButtonProps {
  /** What is deleted, e.g. "Match". Shown as "Delete Match". */
  noun: string;
  busy: boolean;
  disabled: boolean;
  title?: string;
  onDelete: () => void;
}

/**
 * Two-step delete for recordings, which cannot be recovered. Give it the item's
 * id as `key`, so choosing another item never carries an armed button over.
 */
export function ConfirmDeleteButton({
  noun,
  busy,
  disabled,
  title,
  onDelete,
}: ConfirmDeleteButtonProps) {
  const [armed, setArmed] = useState(false);

  if (!armed || busy || disabled) {
    return (
      <button
        type="button"
        className="btn btn-compact btn-danger-quiet"
        disabled={disabled || busy}
        title={title}
        onClick={() => setArmed(true)}
      >
        <IconTrash size={14} />
        <span>{busy ? 'Deleting…' : `Delete ${noun}`}</span>
      </button>
    );
  }
  return (
    <>
      <button type="button" className="btn btn-compact" autoFocus onClick={() => setArmed(false)}>
        Keep
      </button>
      <button
        type="button"
        className="btn btn-danger btn-compact"
        onClick={() => {
          setArmed(false);
          onDelete();
        }}
      >
        <IconTrash size={14} />
        <span>Delete permanently</span>
      </button>
    </>
  );
}
