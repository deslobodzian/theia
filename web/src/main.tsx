import {Component, StrictMode, type ErrorInfo, type ReactNode} from 'react';
import {createRoot} from 'react-dom/client';
import {App} from './App';
import './styles.css';

interface ErrorBoundaryState {
  error: Error | null;
}

class ConsoleErrorBoundary extends Component<
  {children: ReactNode},
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = {error: null};

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {error};
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Error is rendered in the fallback UI for operator recovery.
  }

  render() {
    if (this.state.error) {
      return (
        <main className="app-main" role="alert">
          <div className="alert-banner alert-banner-fault">
            <div className="alert-body stack-sm">
              <span className="alert-title">
                Vision Console Render Error
              </span>
              <p className="alert-detail mono">
                {this.state.error.message}
              </p>
              <div className="row-wrap">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => window.location.reload()}
                >
                  Reload Console
                </button>
              </div>
            </div>
          </div>
        </main>
      );
    }
    return this.props.children;
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ConsoleErrorBoundary>
      <App />
    </ConsoleErrorBoundary>
  </StrictMode>,
);
