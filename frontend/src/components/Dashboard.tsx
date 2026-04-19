"use client";

import React, { useState } from 'react';
import { LineChart, Line, AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { Play, Activity, Battery, Zap, Clock, TrendingDown } from 'lucide-react';
import axios from 'axios';

export default function Dashboard() {
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<any>(null);
  
  // Custom Time Inputs
  const [arrivalHr, setArrivalHr] = useState<number>(18);
  const [departureHr, setDepartureHr] = useState<number>(8);

  const startSimulation = async () => {
    setLoading(true);
    try {
      const response = await axios.post("http://localhost:8080/simulate", {
        num_agents: 2,
        episodes: 15,
        arrival_hr: arrivalHr,
        departure_hr: departureHr
      });
      console.log(response.data.results);
      setResults(response.data.results);
    } catch (error) {
      console.error("Simulation failed", error);
    } finally {
      setLoading(false);
    }
  };

  const convergenceData = results?.convergence.map((reward: number, idx: number) => ({
    episode: idx,
    reward: Math.round(reward * 100) / 100
  })) || [];

  // Build an overlay dataset for the Area chart (merging Baseline and DRL power for Agent 0)
  const combinedProfileData = React.useMemo(() => {
    if (!results) return [];
    const drlProfile = results.drl_agents[0].profile;
    const baseProfile = results.baseline_agents[0].profile;
    
    return drlProfile.map((drlPoint: any, index: number) => {
      // Find matching hour in baseline securely
      const basePoint = baseProfile.find((b: any) => b.hour === drlPoint.hour) || {};
      return {
        ...drlPoint,
        baseline_power: basePoint.baseline_power || 0,
        baseline_soc: basePoint.baseline_soc || 0,
      };
    });
  }, [results]);

  return (
    <div className="flex flex-col gap-6">
      
      {/* Controls */}
      <div className="glass-panel p-6 rounded-2xl flex flex-col md:flex-row md:items-center justify-between blur-backdrop gap-6">
        <div>
          <h2 className="text-xl font-semibold text-white flex items-center gap-2">
            <Activity className="text-blue-400" /> Control Panel
          </h2>
          <p className="text-gray-400 text-sm mt-1">Configure user constraints and launch AW-FRL.</p>
        </div>
        
        {/* Time Inputs */}
        <div className="flex flex-col sm:flex-row gap-4 items-center">
          <div className="flex items-center gap-2 bg-black/40 px-4 py-2 rounded-lg border border-white/10">
            <Clock className="w-4 h-4 text-gray-400" />
            <div className="flex flex-col">
              <label className="text-[10px] uppercase tracking-wider text-gray-400 font-bold">ArrivalTime</label>
              <select 
                value={arrivalHr} 
                onChange={(e) => setArrivalHr(Number(e.target.value))}
                className="bg-transparent text-white font-mono text-sm outline-none cursor-pointer appearance-none"
              >
                {[...Array(24)].map((_, i) => <option key={i} value={i} className="bg-gray-900 text-white">{i}:00</option>)}
              </select>
            </div>
          </div>
          
          <div className="flex items-center gap-2 bg-black/40 px-4 py-2 rounded-lg border border-white/10">
            <Clock className="w-4 h-4 text-gray-400" />
            <div className="flex flex-col">
              <label className="text-[10px] uppercase tracking-wider text-gray-400 font-bold">DepartureTime</label>
              <select 
                value={departureHr} 
                onChange={(e) => setDepartureHr(Number(e.target.value))}
                className="bg-transparent text-white font-mono text-sm outline-none cursor-pointer appearance-none"
              >
                {[...Array(24)].map((_, i) => <option key={i} value={i} className="bg-gray-900 text-white">{i}:00</option>)}
              </select>
            </div>
          </div>

          <button 
            onClick={startSimulation}
            disabled={loading}
            className="flex items-center gap-2 bg-gradient-to-r from-emerald-500 to-green-600 hover:from-emerald-400 hover:to-green-500 text-white px-6 py-3 rounded-xl font-bold shadow-lg shadow-green-500/30 transition-all disabled:opacity-50"
          >
            {loading ? (
              <span className="animate-pulse">Training Agents...</span>
            ) : (
              <>
                <Play className="w-5 h-5 fill-current" /> Initialize Simulation
              </>
            )}
          </button>
        </div>
      </div>

      {results && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 animate-fade-in pb-10">
          
          {/* Convergence Chart */}
          <div className="glass-panel p-6 rounded-2xl blur-backdrop">
            <h3 className="text-lg font-medium text-white mb-4 flex items-center gap-2">
              <Activity className="text-purple-400" />
              Federated Learning Convergence
            </h3>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={convergenceData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ffffff20" />
                  <XAxis dataKey="episode" stroke="#aaa" />
                  <YAxis stroke="#aaa" />
                  <Tooltip 
                    contentStyle={{ backgroundColor: 'rgba(0,0,0,0.8)', border: '1px solid rgba(255,255,255,0.1)' }}
                    itemStyle={{ color: '#a855f7' }}
                  />
                  <Line type="monotone" dataKey="reward" stroke="#a855f7" strokeWidth={3} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Load Profile (Agent 0) */}
          <div className="glass-panel p-6 rounded-2xl blur-backdrop">
            <div className="flex justify-between items-start mb-4">
              <h3 className="text-lg font-medium text-white flex items-center gap-2">
                <Zap className="text-yellow-400" /> Continuous Power Schedule
              </h3>
            </div>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={combinedProfileData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ffffff20" />
                  <XAxis dataKey="time" stroke="#aaa" tickFormatter={(t) => `${t}:00`} />
                  <YAxis stroke="#aaa" />
                  <Tooltip 
                    contentStyle={{ backgroundColor: 'rgba(0,0,0,0.8)', border: '1px solid rgba(255,255,255,0.1)' }}
                  />
                  <Legend />
                  <Area type="step" dataKey="baseline_power" name="Baseline (No AI) kW" stroke="#6b7280" fill="transparent" strokeDasharray="5 5" strokeWidth={2} />
                  <Area type="step" dataKey="power" name="DRL Optimized (kW)" stroke="#3b82f6" fill="#3b82f640" strokeWidth={2} />
                  <Area type="monotone" dataKey="price" name="Price ($)" stroke="#ef4444" fill="none" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* SoC Profile (Agent 0) and Metrics Overlay */}
          <div className="lg:col-span-2 grid grid-cols-1 md:grid-cols-3 gap-6">
            
            {/* Battery Line Chart */}
            <div className="glass-panel p-6 rounded-2xl blur-backdrop md:col-span-2">
              <h3 className="text-lg font-medium text-white mb-4 flex items-center gap-2">
                <Battery className="text-green-400" />
                Battery State of Charge (CMDP Constraint)
              </h3>
              <div className="h-48 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={combinedProfileData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff20" />
                    <XAxis dataKey="time" stroke="#aaa" tickFormatter={(t) => `${t}:00`} />
                    <YAxis domain={[0, 100]} stroke="#aaa" />
                    <Tooltip 
                      contentStyle={{ backgroundColor: 'rgba(0,0,0,0.8)', border: '1px solid rgba(255,255,255,0.1)' }}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="baseline_soc" name="Baseline SoC (%)" stroke="#6b7280" strokeWidth={2} strokeDasharray="5 5" dot={false} />
                    <Line type="monotone" dataKey="soc" name="DRL Target SoC (%)" stroke="#10b981" strokeWidth={3} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <p className="text-xs text-gray-400 mt-2">
                * The AI safely defers charging to off-peak pricing hours while guaranteeing exactly 95%+ SoC before the user-defined departure deadline.
              </p>
            </div>

            {/* AI Cost Savings Metric */}
            <div className="glass-panel p-6 rounded-2xl blur-backdrop flex flex-col justify-center items-center text-center">
               <div className="p-4 bg-emerald-500/10 rounded-full mb-4 inline-flex">
                 <TrendingDown className="w-8 h-8 text-emerald-400" />
               </div>
               <h3 className="text-gray-400 font-bold uppercase tracking-widest text-xs mb-1">Total Cost Savings</h3>
               <div className="text-4xl font-extrabold text-white mb-2">
                 {((1 - (results.drl_agents[0].total_cost / results.baseline_agents[0].total_cost)) * 100).toFixed(1)}%
               </div>
               <p className="text-sm text-emerald-400 font-medium bg-emerald-500/10 px-3 py-1 rounded-full">
                 vs. Baseline Algorithm
               </p>
               <div className="flex gap-4 mt-6 text-xs text-gray-500">
                  <div className="flex flex-col">
                    <span>Baseline Cost</span>
                    <span className="text-gray-300 font-mono">${results.baseline_agents[0].total_cost.toFixed(2)}</span>
                  </div>
                  <div className="flex flex-col">
                    <span>AI Model Cost</span>
                    <span className="text-emerald-400 font-mono">${results.drl_agents[0].total_cost.toFixed(2)}</span>
                  </div>
               </div>
            </div>

          </div>
          
        </div>
      )}
    </div>
  );
}
