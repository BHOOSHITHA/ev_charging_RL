import Spline from '@splinetool/react-spline/next';
import Dashboard from '@/components/Dashboard';

export default function Home() {
  return (
    <main className="relative w-screen h-screen overflow-hidden bg-[#0a0a0a] flex">
      
      {/* 3D Spline Interactive Object (Background) */}
      <div className="absolute inset-0 w-full h-full z-0 pointer-events-none overflow-hidden flex items-center justify-center opacity-60 mt-[15vh]">
        <div className="w-[120%] h-[120%] lg:w-[100%] lg:h-[100%] translate-y-[10%]">
          <Spline
            scene="https://prod.spline.design/bTrcwcQe2wdpqVN1/scene.splinecode" 
          />
        </div>
      </div>

      {/* Dashboard Foreground Overlay (Full Width) */}
      <div className="relative z-10 w-full h-full p-4 sm:p-8 overflow-y-auto no-scrollbar bg-black/40">
        <div className="w-full max-w-[1400px] mx-auto flex flex-col gap-6 pt-4 pb-12">
          
          <header className="glass-panel p-6 sm:p-8 rounded-3xl animate-fade-in blur-backdrop border border-white/5 shadow-2xl relative overflow-hidden">
            <div className="absolute inset-0 bg-gradient-to-br from-emerald-500/10 to-transparent pointer-events-none"></div>
            <div className="relative z-10 flex flex-col sm:flex-row sm:justify-between sm:items-center gap-4">
              <div>
                <h1 className="text-3xl sm:text-4xl font-extrabold bg-clip-text text-transparent bg-gradient-to-r from-emerald-400 to-cyan-500 drop-shadow-sm mb-2">
                  DRL EV Optimizer
                </h1>
                <p className="text-gray-300 text-sm sm:text-base font-medium">
                  Continuous Power Control • Federated Learning • Safe CMDP
                </p>
              </div>
              <div className="px-4 py-2 bg-emerald-500/10 border border-emerald-500/30 rounded-full inline-flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></div>
                <span className="text-xs font-bold tracking-widest text-emerald-400 uppercase">
                  System Optimal
                </span>
              </div>
            </div>
          </header>
          
          {/* Main Dashboard Data */}
          <Dashboard />
          
        </div>
      </div>
    </main>
  );
}
