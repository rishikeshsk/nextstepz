import React from 'react';
import { ChevronDown, ChevronUp, ExternalLink, Loader2 } from 'lucide-react';
import type { InternshipDetailResponse, ScoredRecommendation } from '../types/internship';

interface RecommendationCardProps {
  recommendation: ScoredRecommendation;
  rank: number;
}

export function RecommendationCard({ recommendation, rank }: RecommendationCardProps) {
  const [expanded, setExpanded] = React.useState(false);
  const [liveDetail, setLiveDetail] = React.useState<InternshipDetailResponse | null>(null);
  const [isLoadingDetail, setIsLoadingDetail] = React.useState(false);
  const { internship, matchedSkills, missingSkills, matchReasons } = recommendation;

  const handleToggleDetails = async () => {
    const nextExpanded = !expanded;
    setExpanded(nextExpanded);

    if (nextExpanded && !liveDetail && !isLoadingDetail) {
      setIsLoadingDetail(true);
      try {
        const res = await fetch(`/api/internships/${encodeURIComponent(internship.id)}`);
        if (res.ok) {
          const data = (await res.json()) as InternshipDetailResponse;
          setLiveDetail(data);
        }
      } catch {
        // Retain catalogue details silently if live HTML fetch fails
      } finally {
        setIsLoadingDetail(false);
      }
    }
  };

  return (
    <article className="bg-white border border-slate-200 rounded-lg p-5 transition-colors hover:border-slate-300">
      <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4">
        <div className="min-w-0 flex-1 space-y-2">
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
            <span className="font-mono font-semibold text-slate-700 tabular-nums">
              #{String(rank).padStart(2, '0')}
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-medium text-slate-800">{internship.organization}</span>
            <span aria-hidden="true">·</span>
            <span>{internship.category}</span>
            <span aria-hidden="true">·</span>
            <span>{internship.verified ? 'AICTE Verified' : 'Partner Listing'}</span>
          </div>

          <h3 className="font-display text-base sm:text-lg font-semibold text-slate-900 leading-snug">
            {internship.title}
          </h3>

          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-slate-600 font-mono tabular-nums">
            <span>{internship.mode}</span>
            <span aria-hidden="true">·</span>
            <span>{internship.location}</span>
            <span aria-hidden="true">·</span>
            <span>{internship.duration}</span>
            <span aria-hidden="true">·</span>
            <span className="font-semibold text-slate-800">{internship.stipendDisplay}</span>
            <span aria-hidden="true">·</span>
            <span className={internship.daysLeft <= 3 ? 'text-amber-700 font-semibold' : ''}>
              {internship.daysLeft}d left
            </span>
          </div>

          {matchReasons[0] && (
            <p className="text-xs text-slate-600 leading-relaxed pt-0.5">{matchReasons[0]}</p>
          )}

          {(matchedSkills.length > 0 || missingSkills.length > 0) && (
            <div className="pt-0.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
              {matchedSkills.length > 0 && (
                <span className="text-slate-700">
                  <strong className="font-medium text-emerald-700">Matched:</strong>{' '}
                  {matchedSkills.slice(0, 5).join(', ')}
                </span>
              )}
              {missingSkills.length > 0 && (
                <span className="text-slate-500">
                  <strong className="font-medium text-amber-700">Gap:</strong>{' '}
                  {missingSkills.slice(0, 3).join(', ')}
                </span>
              )}
            </div>
          )}
        </div>

        <div className="flex sm:flex-col items-center sm:items-end justify-end gap-2.5 shrink-0 pt-2 sm:pt-0 border-t sm:border-t-0 border-slate-100">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void handleToggleDetails()}
              aria-expanded={expanded}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              <span>{expanded ? 'Hide details' : 'View details'}</span>
              {expanded ? (
                <ChevronUp className="h-3.5 w-3.5" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" />
              )}
            </button>

            {internship.portalUrl && (
              <a
                href={internship.portalUrl}
                target="_blank"
                rel="noopener noreferrer"
                aria-label={`Apply to ${internship.title} on AICTE portal`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
              >
                <span>Apply</span>
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            )}
          </div>
        </div>
      </div>

      {expanded && (
        <div className="mt-4 pt-4 border-t border-slate-100 space-y-2.5 text-xs text-slate-600 leading-relaxed">
          {internship.description && <p>{internship.description}</p>}
          {internship.skills.length > 0 && (
            <p>
              <strong className="font-semibold text-slate-800">Required Skills:</strong>{' '}
              {internship.skills.join(', ')}
            </p>
          )}
          {internship.eligibility.length > 0 && (
            <p>
              <strong className="font-semibold text-slate-800">Eligibility:</strong>{' '}
              {internship.eligibility.join(' · ')}
            </p>
          )}
          {isLoadingDetail ? (
            <p className="inline-flex items-center gap-1.5 text-slate-500">
              <Loader2 className="h-3 w-3 animate-spin" />
              <span>Scraping live AICTE listing page…</span>
            </p>
          ) : liveDetail?.scrapeStatus === 'live_html' && (liveDetail.pageTitle || liveDetail.metaDescription) ? (
            <div className="bg-slate-50 border border-slate-200 rounded-md px-3 py-2 space-y-1">
              <p className="font-medium text-slate-800">
                Live Portal Scrape{liveDetail.pageTitle ? ` · ${liveDetail.pageTitle}` : ''}
              </p>
              {liveDetail.metaDescription && <p className="text-slate-600">{liveDetail.metaDescription}</p>}
            </div>
          ) : null}
        </div>
      )}
    </article>
  );
}

