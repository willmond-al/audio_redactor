export const TYPE_LABELS: Record<string, string> = {
  PERSON: "Name",
  STREET_ADDRESS: "Street address",
  UK_POSTCODE: "Postcode",
};

export const typeLabel = (entityType: string) => TYPE_LABELS[entityType] ?? entityType;
